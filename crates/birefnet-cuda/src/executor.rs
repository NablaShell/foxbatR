use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr,
    DevicePtrMut, DeviceRepr, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;

use crate::arena::{
    BatchPlan, BufferRegion, InputKind, StaticArena, TensorId, TensorShape, MAX_DIMS,
};
use crate::ops_cublas::{AutotuneGemmJob, ComputePrecision, CublasOps, RowMajorGemmConfig};

const IM2COL_SCRATCH_ELEMS: usize = 67_108_864; // 128 MiB in FP16

// ============================================================================
// C-ABI Kernel Parameter Structs (must match kernels/*.cu exactly)
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Broadcast1Params {
    out_dims: [u32; MAX_DIMS],
    a_strides: [u64; MAX_DIMS],
    b_strides: [u64; MAX_DIMS],
    ndim: u32,
    cols: u32,
    rows: u64,
}
unsafe impl DeviceRepr for Broadcast1Params {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct BroadcastBinaryParams {
    out_dims: [u32; MAX_DIMS],
    a_strides: [u64; MAX_DIMS],
    b_strides: [u64; MAX_DIMS],
    ndim: u32,
    op: u32,
    total: u64,
}
unsafe impl DeviceRepr for BroadcastBinaryParams {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct StridedCopyParams {
    dims: [u32; MAX_DIMS],
    src_strides: [i64; MAX_DIMS],
    dst_strides: [i64; MAX_DIMS],
    src_offset: u64,
    dst_offset: u64,
    total: u64,
    ndim: u32,
    _pad: u32,
}
unsafe impl DeviceRepr for StridedCopyParams {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Conv2dGeneralParams {
    n: u32,
    c_in: u32,
    h_in: u32,
    w_in: u32,
    c_out: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    stride_h: u32,
    stride_w: u32,
    pad_top: u32,
    pad_left: u32,
    dil_h: u32,
    dil_w: u32,
    group: u32,
    has_bias: u32,
    _pad: u32,
}
unsafe impl DeviceRepr for Conv2dGeneralParams {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Im2ColParams {
    c_in: u32,
    h_in: u32,
    w_in: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    stride_h: u32,
    stride_w: u32,
    pad_top: u32,
    pad_left: u32,
    dil_h: u32,
    dil_w: u32,
    p_start: u32,
    p_count: u32,
    k_col: u32,
}
unsafe impl DeviceRepr for Im2ColParams {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct ResizeParams {
    n: u32,
    c: u32,
    h_in: u32,
    w_in: u32,
    h_out: u32,
    w_out: u32,
    mode: u32,         // 0 = bilinear, 1 = nearest
    coord_mode: u32,   // 0 = half_pixel, 1 = align_corners, 2 = asymmetric
    nearest_mode: u32, // 0 = floor, 1 = round_prefer_floor, 2 = ceil
    _pad: u32,
}
unsafe impl DeviceRepr for ResizeParams {}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GridSampleParams {
    n: u32,
    c: u32,
    h_in: u32,
    w_in: u32,
    h_out: u32,
    w_out: u32,
    align_corners: u32,
    _pad: u32,
}
unsafe impl DeviceRepr for GridSampleParams {}

// ============================================================================
// Pre-compiled Execution Plan (zero runtime allocations / lookups)
// ============================================================================

#[derive(Debug, Clone)]
struct ConcatPiece {
    input_id: TensorId,
    params: StridedCopyParams,
    contig_byte_offset: Option<(usize, usize)>, // (dst_elem_off, elem_count) when contiguous
}

#[derive(Debug, Clone)]
enum BinaryPlan {
    SameShape { n: u64 },
    ScalarRhs { n: u64, scalar: f32 },
    ScalarLhs { n: u64, scalar: f32 },
    Bias1D { rows: u64, cols: u32 },
    Broadcast(BroadcastBinaryParams),
}

#[derive(Debug, Clone)]
enum ConvPlan {
    OneByOne {
        n: u32,
        c_in: u32,
        c_out: u32,
        hw: u64,
    },
    Im2ColGemm {
        n: u32,
        c_in: u32,
        h_in: u32,
        w_in: u32,
        c_out: u32,
        h_out: u32,
        w_out: u32,
        kh: u32,
        kw: u32,
        stride_h: u32,
        stride_w: u32,
        pad_top: u32,
        pad_left: u32,
        dil_h: u32,
        dil_w: u32,
        k_col: u32,
    },
    General(Conv2dGeneralParams),
}

#[derive(Debug, Clone)]
enum OpKind {
    Conv(ConvPlan),
    GlobalAvgPool {
        nc: u32,
        spatial: u64,
    },
    Resize {
        identity: bool,
        params: ResizeParams,
    },
    GridSample(GridSampleParams),
    LayerNorm {
        rows: u32,
        cols: u32,
        eps: f32,
    },
    Softmax {
        rows: u64,
        cols: u32,
    },
    Gemm {
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    },
    MatMul,
    Binary {
        op: u32,
        plan: BinaryPlan,
    },
    Unary {
        op: u32,
        n: u64,
    },
    StridedCopy(StridedCopyParams),
    Pad(StridedCopyParams),
    Concat(Vec<ConcatPiece>),
    ZeroCopyMeta {
        target_shape: TensorShape,
        needs_relocate: bool,
    },
}

#[derive(Debug, Clone)]
struct CompiledNode {
    id: usize,
    op_type: String,
    kind: OpKind,
    inputs: Vec<Option<TensorId>>,
    output: TensorId,
    output_last_node: isize,
}

struct Kernels {
    _swin_module: Arc<CudaModule>,
    _decoder_module: Arc<CudaModule>,
    layer_norm: CudaFunction,
    softmax_warp: CudaFunction,
    softmax_block: CudaFunction,
    fused_add_softmax_warp: CudaFunction,
    ewise_unary: CudaFunction,
    ewise_binary_same: CudaFunction,
    ewise_binary_scalar: CudaFunction,
    add_bias_1d_inplace: CudaFunction,
    add_bias_gelu: CudaFunction,
    ewise_binary_broadcast: CudaFunction,
    ewise_binary_broadcast_h2: CudaFunction,
    strided_copy: CudaFunction,
    strided_copy_h2: CudaFunction,
    conv2d_general: CudaFunction,
    im2col_chunk: CudaFunction,
    add_bias_chw: CudaFunction,
    global_avg_pool: CudaFunction,
    resize: CudaFunction,
    grid_sample: CudaFunction,
}

impl Kernels {
    fn load(arena: &StaticArena) -> Result<Self> {
        let ptx_dir = Path::new(env!("BIREFNET_PTX_DIR"));
        let swin_ptx = ptx_dir.join("swin_ops.ptx");
        let dec_ptx = ptx_dir.join("decoder_ops.ptx");
        let swin_mod = arena
            .context()
            .load_module(Ptx::from_file(&swin_ptx))
            .with_context(|| format!("failed to load {}", swin_ptx.display()))?;
        let dec_mod = arena
            .context()
            .load_module(Ptx::from_file(&dec_ptx))
            .with_context(|| format!("failed to load {}", dec_ptx.display()))?;
        Ok(Self {
            layer_norm: swin_mod.load_function("layer_norm_fp16")?,
            softmax_warp: swin_mod.load_function("softmax_warp_fp16")?,
            softmax_block: swin_mod.load_function("softmax_block_fp16")?,
            fused_add_softmax_warp: swin_mod.load_function("fused_add_softmax_warp_fp16")?,
            ewise_unary: swin_mod.load_function("elementwise_unary_fp16")?,
            ewise_binary_same: swin_mod.load_function("elementwise_binary_same_fp16")?,
            ewise_binary_scalar: swin_mod.load_function("elementwise_binary_scalar_fp16")?,
            add_bias_1d_inplace: swin_mod.load_function("add_bias_1d_inplace_fp16")?,
            add_bias_gelu: swin_mod.load_function("add_bias_gelu_fp16")?,
            ewise_binary_broadcast: swin_mod.load_function("elementwise_binary_broadcast_fp16")?,
            ewise_binary_broadcast_h2: swin_mod.load_function("elementwise_binary_broadcast_h2_fp16")?,
            strided_copy: swin_mod.load_function("strided_copy_fp16")?,
            strided_copy_h2: swin_mod.load_function("strided_copy_h2_fp16")?,
            conv2d_general: dec_mod.load_function("conv2d_general_fp16")?,
            im2col_chunk: dec_mod.load_function("im2col_chunk_fp16")?,
            add_bias_chw: dec_mod.load_function("add_bias_chw_fp16")?,
            global_avg_pool: dec_mod.load_function("global_avg_pool_fp16")?,
            resize: dec_mod.load_function("resize_fp16")?,
            grid_sample: dec_mod.load_function("grid_sample_fp16")?,
            _swin_module: swin_mod,
            _decoder_module: dec_mod,
        })
    }
}

/// Complete CUDA inference executor for BiRefNet-ToonOut (`graph_plan.json`).
pub struct GraphExecutor {
    arena: StaticArena,
    cublas: CublasOps,
    kernels: Kernels,
    im2col_buf: CudaSlice<half::f16>,
    nodes: Vec<CompiledNode>,
}

impl GraphExecutor {
    pub fn new(arena: StaticArena, batch_plan: &BatchPlan) -> Result<Self> {
        Self::with_precision(arena, batch_plan, ComputePrecision::default())
    }

    pub fn with_precision(
        arena: StaticArena,
        batch_plan: &BatchPlan,
        precision: ComputePrecision,
    ) -> Result<Self> {
        let kernels = Kernels::load(&arena)?;
        let cublas = CublasOps::with_precision(arena.stream().clone(), precision)?;
        // SAFETY: `im2col_buf` is overwritten before every read inside `im2col_chunk_fp16`.
        let im2col_buf = unsafe { arena.stream().alloc::<half::f16>(IM2COL_SCRATCH_ELEMS) }
            .context("failed to allocate 64 MiB im2col scratch buffer")?;
        let nodes = compile_nodes(&arena, batch_plan)?;
        let jobs = collect_autotune_jobs(&arena, &nodes)?;
        cublas.autotune_shapes(&jobs)?;
        Ok(Self {
            arena,
            cublas,
            kernels,
            im2col_buf,
            nodes,
        })
    }

    #[inline]
    pub fn arena(&self) -> &StaticArena {
        &self.arena
    }

    #[inline]
    pub fn arena_mut(&mut self) -> &mut StaticArena {
        &mut self.arena
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Total device VRAM held by this executor (activation arena + weights + im2col scratch).
    #[inline]
    pub fn total_vram_bytes(&self) -> usize {
        self.arena.total_vram_bytes() + self.im2col_buf.len() * std::mem::size_of::<half::f16>()
    }

    /// Execute nodes `0..=end_node` (or all nodes if `stop_at_node == None`),
    /// synchronize the stream, and return the output [`TensorId`] of `end_node`.
    pub fn run_until(&mut self, stop_at_node: Option<usize>) -> Result<TensorId> {
        ensure!(!self.nodes.is_empty(), "graph has no nodes");
        let end_idx = stop_at_node.unwrap_or(self.nodes.len() - 1);
        ensure!(
            end_idx < self.nodes.len(),
            "stop_at_node={end_idx} out of range (num_nodes={})",
            self.nodes.len()
        );

        self.arena.reset_aliases();

        let mut i = 0usize;
        while i <= end_idx {
            if let Some(next_i) = self.try_fused_gemm_gelu(i, end_idx)? {
                i = next_i;
                continue;
            }
            if let Some(next_i) = self.try_fused_add_softmax(i, end_idx)? {
                i = next_i;
                continue;
            }
            self.exec_single(i)?;
            i += 1;
        }

        self.arena.stream().synchronize()?;
        Ok(self.nodes[end_idx].output)
    }

    /// Execute `0..=end_node`, synchronizing per op-type to measure GPU time breakdown.
    pub fn run_profiled(&mut self, stop_at_node: Option<usize>) -> Result<Vec<(String, usize, f64)>> {
        use std::collections::BTreeMap;
        use std::time::Instant;
        ensure!(!self.nodes.is_empty(), "graph has no nodes");
        let end_idx = stop_at_node.unwrap_or(self.nodes.len() - 1);
        self.arena.reset_aliases();

        let mut stats: BTreeMap<String, (usize, f64)> = BTreeMap::new();
        let mut i = 0usize;
        while i <= end_idx {
            let t0 = Instant::now();
            if let Some(next_i) = self.try_fused_gemm_gelu(i, end_idx)? {
                self.arena.stream().synchronize()?;
                let dt = t0.elapsed().as_secs_f64() * 1e3;
                let e = stats.entry("FusedGemmGelu".to_string()).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += dt;
                i = next_i;
                continue;
            }
            if let Some(next_i) = self.try_fused_add_softmax(i, end_idx)? {
                self.arena.stream().synchronize()?;
                let dt = t0.elapsed().as_secs_f64() * 1e3;
                let e = stats.entry("FusedAddSoftmax".to_string()).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += dt;
                i = next_i;
                continue;
            }
            let op_name = self.nodes[i].op_type.clone();
            self.exec_single(i)?;
            self.arena.stream().synchronize()?;
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            let e = stats.entry(op_name).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += dt;
            i += 1;
        }
        let mut out: Vec<(String, usize, f64)> = stats
            .into_iter()
            .map(|(k, (c, ms))| (k, c, ms))
            .collect();
        out.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        Ok(out)
    }

    fn try_fused_gemm_gelu(&mut self, i: usize, end_idx: usize) -> Result<Option<usize>> {
        if i + 5 > end_idx {
            return Ok(None);
        }
        let n0 = &self.nodes[i];
        let n1 = &self.nodes[i + 1];
        let n2 = &self.nodes[i + 2];
        let n3 = &self.nodes[i + 3];
        let n4 = &self.nodes[i + 4];
        let n5 = &self.nodes[i + 5];

        let OpKind::Gemm {
            trans_a: false,
            trans_b: false,
            alpha,
            beta,
        } = n0.kind
        else {
            return Ok(None);
        };
        if (alpha - 1.0).abs() > 1e-6 || (beta - 1.0).abs() > 1e-6 {
            return Ok(None);
        }
        if !matches!(n1.kind, OpKind::Binary { op: 3, .. })
            || !matches!(n2.kind, OpKind::Unary { op: 0, .. })
            || !matches!(n3.kind, OpKind::Binary { op: 0, .. })
            || !matches!(n4.kind, OpKind::Binary { op: 1, .. })
            || !matches!(n5.kind, OpKind::Binary { op: 1, .. })
        {
            return Ok(None);
        }

        let t0 = n0.output;
        let t1 = n1.output;
        let t2 = n2.output;
        let t3 = n3.output;
        let t4 = n4.output;
        if n0.output_last_node > (i + 5) as isize
            || n1.output_last_node > (i + 5) as isize
            || n2.output_last_node > (i + 5) as isize
            || n3.output_last_node > (i + 5) as isize
            || n4.output_last_node > (i + 5) as isize
        {
            return Ok(None);
        }
        if n1.inputs.first().copied().flatten() != Some(t0)
            || n2.inputs.first().copied().flatten() != Some(t1)
            || n3.inputs.first().copied().flatten() != Some(t2)
            || n4.inputs.as_slice() != [Some(t0), Some(t3)]
            || n5.inputs.first().copied().flatten() != Some(t4)
        {
            return Ok(None);
        }

        let Some(c_div) = n1
            .inputs
            .get(1)
            .copied()
            .flatten()
            .and_then(|id| self.arena.const_f16_scalar(id))
        else {
            return Ok(None);
        };
        let Some(c_add) = n3
            .inputs
            .get(1)
            .copied()
            .flatten()
            .and_then(|id| self.arena.const_f16_scalar(id))
        else {
            return Ok(None);
        };
        let Some(c_mul) = n5
            .inputs
            .get(1)
            .copied()
            .flatten()
            .and_then(|id| self.arena.const_f16_scalar(id))
        else {
            return Ok(None);
        };
        if (c_div.to_f32() - std::f32::consts::SQRT_2).abs() > 5e-3
            || (c_add.to_f32() - 1.0).abs() > 1e-3
            || (c_mul.to_f32() - 0.5).abs() > 1e-3
        {
            return Ok(None);
        }

        let out_id = n5.output;
        let t0_base = *self.arena.base_slot(t0)?;
        let out_slot = *self.arena.base_slot(out_id)?;
        let safe_overlap = t0_base.region != BufferRegion::Arena
            || (t0_base.offset + t0_base.nbytes <= out_slot.offset
                || out_slot.offset + out_slot.nbytes <= t0_base.offset)
            || (t0_base.offset == out_slot.offset && t0_base.nbytes == out_slot.nbytes);
        if !safe_overlap {
            return Ok(None);
        }

        let a_id = n0.inputs[0].context("Gemm missing A")?;
        let w_id = n0.inputs[1].context("Gemm missing B")?;
        let bias_id = n0.inputs.get(2).copied().flatten();
        let cublas = &self.cublas;
        self.arena.with_output(t0, |reads, out| {
            let a = reads.view(a_id)?;
            let w = reads.view(w_id)?;
            cublas.gemm(&a, &w, None, out, false, false, 1.0, 0.0)
        })?;

        let stream = self.arena.stream().clone();
        let func = &self.kernels.add_bias_gelu;
        self.arena
            .with_maybe_inplace_output(out_id, t0, |reads, is_inplace, out| {
                let os = out.tensor_shape();
                ensure!(os.ndim() == 2, "fused Gemm+GELU expects 2D shape");
                let rows = os.as_slice()[0] as u64;
                let cols = os.as_slice()[1] as u32;

                let bias_f16 = bias_id.map(|id| reads.view(id)?.as_f16()).transpose()?;
                let (bias_ptr, _rec_b) = match bias_f16.as_ref() {
                    Some(bv) => {
                        let (p, r) = bv.device_ptr(&stream);
                        (p, Some(r))
                    }
                    None => (0u64, None),
                };
                let elems = if (cols & 1) == 0 {
                    rows * (cols as u64 / 2)
                } else {
                    rows * cols as u64
                };
                let cfg = launch_1d(elems);
                if is_inplace {
                    let mut out_f16 = out.as_f16_mut()?;
                    let (y_ptr, _rec_y) = out_f16.device_ptr_mut(&stream);
                    let x_ptr = y_ptr;
                    unsafe {
                        stream
                            .launch_builder(func)
                            .arg(&x_ptr)
                            .arg(&bias_ptr)
                            .arg(&y_ptr)
                            .arg(&rows)
                            .arg(&cols)
                            .launch(cfg)?;
                    }
                } else {
                    let x_f16 = reads.view(t0)?.as_f16()?;
                    let (x_ptr, _rec_x) = x_f16.device_ptr(&stream);
                    let mut out_f16 = out.as_f16_mut()?;
                    unsafe {
                        stream
                            .launch_builder(func)
                            .arg(&x_ptr)
                            .arg(&bias_ptr)
                            .arg(&mut out_f16)
                            .arg(&rows)
                            .arg(&cols)
                            .launch(cfg)?;
                    }
                }
                Ok(())
            })?;

        Ok(Some(i + 6))
    }

    fn try_fused_add_softmax(&mut self, i: usize, end_idx: usize) -> Result<Option<usize>> {
        if i + 1 <= end_idx {
            let n0 = &self.nodes[i];
            let n1 = &self.nodes[i + 1];
            if matches!(n0.kind, OpKind::Binary { op: 0, .. })
                && matches!(n1.kind, OpKind::Softmax { .. })
                && n0.output_last_node <= (i + 1) as isize
                && n1.inputs.first().copied().flatten() == Some(n0.output)
            {
                let a_id = n0.inputs[0].context("Add missing lhs")?;
                let b_id = n0.inputs[1].context("Add missing rhs")?;
                let out_id = n1.output;
                let a_slot = *self.arena.slot(a_id)?;
                let b_slot = *self.arena.slot(b_id)?;
                let out_slot = *self.arena.base_slot(out_id)?;
                let cols = *a_slot.shape.as_slice().last().unwrap_or(&0);
                let safe_overlap = a_slot.region != BufferRegion::Arena
                    || (a_slot.offset + a_slot.nbytes <= out_slot.offset
                        || out_slot.offset + out_slot.nbytes <= a_slot.offset)
                    || (a_slot.offset == out_slot.offset && a_slot.nbytes == out_slot.nbytes);
                if cols > 0 && cols <= 256 && a_slot.shape == out_slot.shape && safe_overlap {
                    let (p_bias, _) =
                        build_broadcast1_params(a_slot.shape.as_slice(), b_slot.shape.as_slice())?;
                    let stream = self.arena.stream().clone();
                    let func = &self.kernels.fused_add_softmax_warp;
                    let cfg = launch_warp_rows(p_bias.rows);
                    self.arena.with_maybe_inplace_output(
                        out_id,
                        a_id,
                        |reads, is_inplace, out| {
                            let b = reads.view(b_id)?.as_f16()?;
                            let null_mask = 0u64;
                            let empty_p = p_bias;
                            if is_inplace {
                                let mut y = out.as_f16_mut()?;
                                let (y_ptr, _rec_y) = y.device_ptr_mut(&stream);
                                let x_ptr = y_ptr;
                                unsafe {
                                    stream
                                        .launch_builder(func)
                                        .arg(&x_ptr)
                                        .arg(&b)
                                        .arg(&null_mask)
                                        .arg(&y_ptr)
                                        .arg(&p_bias)
                                        .arg(&empty_p)
                                        .launch(cfg)?;
                                }
                            } else {
                                let a = reads.view(a_id)?.as_f16()?;
                                let (x_ptr, _rec_x) = a.device_ptr(&stream);
                                let mut y = out.as_f16_mut()?;
                                unsafe {
                                    stream
                                        .launch_builder(func)
                                        .arg(&x_ptr)
                                        .arg(&b)
                                        .arg(&null_mask)
                                        .arg(&mut y)
                                        .arg(&p_bias)
                                        .arg(&empty_p)
                                        .launch(cfg)?;
                                }
                            }
                            Ok(())
                        },
                    )?;
                    return Ok(Some(i + 2));
                }
            }
        }

        if i + 4 <= end_idx {
            let n0 = &self.nodes[i];
            let n1 = &self.nodes[i + 1];
            let n2 = &self.nodes[i + 2];
            let n3 = &self.nodes[i + 3];
            let n4 = &self.nodes[i + 4];
            if matches!(n0.kind, OpKind::Binary { op: 0, .. })
                && matches!(n1.kind, OpKind::ZeroCopyMeta { .. })
                && matches!(n2.kind, OpKind::Binary { op: 0, .. })
                && matches!(n3.kind, OpKind::ZeroCopyMeta { .. })
                && matches!(n4.kind, OpKind::Softmax { .. })
                && n0.output_last_node <= (i + 4) as isize
                && n1.output_last_node <= (i + 4) as isize
                && n2.output_last_node <= (i + 4) as isize
                && n3.output_last_node <= (i + 4) as isize
                && n1.inputs.first().copied().flatten() == Some(n0.output)
                && n2.inputs.first().copied().flatten() == Some(n1.output)
                && n3.inputs.first().copied().flatten() == Some(n2.output)
                && n4.inputs.first().copied().flatten() == Some(n3.output)
            {
                let x_id = n0.inputs[0].context("Add missing lhs")?;
                let bias_id = n0.inputs[1].context("Add missing bias")?;
                let mask_id = n2.inputs[1].context("Add missing mask")?;
                let out_id = n4.output;

                let x_slot = *self.arena.slot(x_id)?;
                let x_shape = x_slot.shape;
                let r_shape = self.arena.base_slot(n1.output)?.shape;
                let bias_shape = self.arena.slot(bias_id)?.shape;
                let mask_shape = self.arena.slot(mask_id)?.shape;
                let out_slot = *self.arena.base_slot(out_id)?;
                let out_shape = out_slot.shape;
                let cols = *out_shape.as_slice().last().unwrap_or(&0);
                let safe_overlap = x_slot.region != BufferRegion::Arena
                    || (x_slot.offset + x_slot.nbytes <= out_slot.offset
                        || out_slot.offset + out_slot.nbytes <= x_slot.offset)
                    || (x_slot.offset == out_slot.offset && x_slot.nbytes == out_slot.nbytes);

                if cols > 0
                    && cols <= 256
                    && x_shape.numel() == r_shape.numel()
                    && x_shape == out_shape
                    && safe_overlap
                {
                    let (p_bias, _) =
                        build_broadcast1_params(x_shape.as_slice(), bias_shape.as_slice())?;
                    let (p_mask, _) =
                        build_broadcast1_params(r_shape.as_slice(), mask_shape.as_slice())?;
                    let stream = self.arena.stream().clone();
                    let func = &self.kernels.fused_add_softmax_warp;
                    let cfg = launch_warp_rows(p_bias.rows);
                    self.arena.with_maybe_inplace_output(
                        out_id,
                        x_id,
                        |reads, is_inplace, out| {
                            let b = reads.view(bias_id)?.as_f16()?;
                            let m = reads.view(mask_id)?.as_f16()?;
                            let (m_ptr, _rec_m) = m.device_ptr(&stream);
                            if is_inplace {
                                let mut y = out.as_f16_mut()?;
                                let (y_ptr, _rec_y) = y.device_ptr_mut(&stream);
                                let x_ptr = y_ptr;
                                unsafe {
                                    stream
                                        .launch_builder(func)
                                        .arg(&x_ptr)
                                        .arg(&b)
                                        .arg(&m_ptr)
                                        .arg(&y_ptr)
                                        .arg(&p_bias)
                                        .arg(&p_mask)
                                        .launch(cfg)?;
                                }
                            } else {
                                let x = reads.view(x_id)?.as_f16()?;
                                let (x_ptr, _rec_x) = x.device_ptr(&stream);
                                let mut y = out.as_f16_mut()?;
                                unsafe {
                                    stream
                                        .launch_builder(func)
                                        .arg(&x_ptr)
                                        .arg(&b)
                                        .arg(&m_ptr)
                                        .arg(&mut y)
                                        .arg(&p_bias)
                                        .arg(&p_mask)
                                        .launch(cfg)?;
                                }
                            }
                            Ok(())
                        },
                    )?;
                    return Ok(Some(i + 5));
                }
            }
        }

        Ok(None)
    }

    fn exec_single(&mut self, idx: usize) -> Result<()> {
        let node = &self.nodes[idx];
        let out_id = node.output;
        let stream = self.arena.stream().clone();

        match &node.kind {
            OpKind::ZeroCopyMeta {
                target_shape,
                needs_relocate,
            } => {
                let src = node.inputs[0]
                    .with_context(|| format!("node {} ({}) missing input 0", node.id, node.op_type))?;
                if *needs_relocate {
                    self.arena.relocate_copy(out_id, src, *target_shape)?;
                } else {
                    self.arena.alias_tensor(out_id, src, *target_shape)?;
                }
            }
            OpKind::Conv(conv_plan) => {
                let x_id = node.inputs[0].context("Conv missing X")?;
                let w_id = node.inputs[1].context("Conv missing W")?;
                let b_id = node.inputs.get(2).copied().flatten();
                let cublas = &self.cublas;
                let kernels = &self.kernels;
                let im2col_buf = &mut self.im2col_buf;

                self.arena.with_output(out_id, |reads, out| {
                    let x_f16 = reads.view(x_id)?.as_f16()?;
                    let w_f16 = reads.view(w_id)?.as_f16()?;
                    let b_f16 = b_id.map(|id| reads.view(id)?.as_f16()).transpose()?;
                    let mut out_f16 = out.as_f16_mut()?;

                    match conv_plan {
                        ConvPlan::OneByOne { n, c_in, c_out, hw } => {
                            let n_usize = *n as usize;
                            let c_in_usize = *c_in as usize;
                            let c_out_usize = *c_out as usize;
                            let hw_usize = *hw as usize;
                            for b in 0..n_usize {
                                let x_b = x_f16.slice(b * c_in_usize * hw_usize..(b + 1) * c_in_usize * hw_usize);
                                let mut y_b = out_f16.slice_mut(b * c_out_usize * hw_usize..(b + 1) * c_out_usize * hw_usize);
                                cublas.gemm_ex(
                                    RowMajorGemmConfig {
                                        trans_a: false,
                                        trans_b: false,
                                        m: c_out_usize,
                                        n: hw_usize,
                                        k: c_in_usize,
                                        lda: c_in_usize,
                                        ldb: hw_usize,
                                        ldc: hw_usize,
                                        alpha: 1.0,
                                        beta: 0.0,
                                    },
                                    &w_f16,
                                    &x_b,
                                    &mut y_b,
                                )?;
                            }
                            if let Some(bias) = b_f16.as_ref() {
                                launch_add_bias_chw(&stream, &kernels.add_bias_chw, &mut out_f16, bias, *n, *c_out, *hw)?;
                            }
                        }
                        ConvPlan::Im2ColGemm {
                            n,
                            c_in,
                            h_in,
                            w_in,
                            c_out,
                            h_out,
                            w_out,
                            kh,
                            kw,
                            stride_h,
                            stride_w,
                            pad_top,
                            pad_left,
                            dil_h,
                            dil_w,
                            k_col,
                        } => {
                            let hw_in = (*h_in as usize) * (*w_in as usize);
                            let hw_out = (*h_out as usize) * (*w_out as usize);
                            let k_col_usize = *k_col as usize;
                            let c_out_usize = *c_out as usize;
                            let max_p_chunk = (IM2COL_SCRATCH_ELEMS / k_col_usize).max(1).min(hw_out);
                            ensure!(
                                k_col_usize <= IM2COL_SCRATCH_ELEMS,
                                "im2col k_col={k_col_usize} exceeds scratch buffer"
                            );

                            for batch in 0..(*n as usize) {
                                let x_b = x_f16.slice(batch * (*c_in as usize) * hw_in..(batch + 1) * (*c_in as usize) * hw_in);
                                let mut y_b = out_f16.slice_mut(batch * c_out_usize * hw_out..(batch + 1) * c_out_usize * hw_out);
                                let mut p_start = 0usize;
                                while p_start < hw_out {
                                    let p_count = (hw_out - p_start).min(max_p_chunk);
                                    let col_elems = k_col_usize * p_count;
                                    let params = Im2ColParams {
                                        c_in: *c_in,
                                        h_in: *h_in,
                                        w_in: *w_in,
                                        h_out: *h_out,
                                        w_out: *w_out,
                                        kh: *kh,
                                        kw: *kw,
                                        stride_h: *stride_h,
                                        stride_w: *stride_w,
                                        pad_top: *pad_top,
                                        pad_left: *pad_left,
                                        dil_h: *dil_h,
                                        dil_w: *dil_w,
                                        p_start: p_start as u32,
                                        p_count: p_count as u32,
                                        k_col: *k_col,
                                    };
                                    {
                                        let mut col_mut = im2col_buf.slice_mut(0..col_elems);
                                        let cfg = LaunchConfig {
                                            grid_dim: (u32::try_from(p_count.div_ceil(256))?, *k_col, 1),
                                            block_dim: (256, 1, 1),
                                            shared_mem_bytes: 0,
                                        };
                                        unsafe {
                                            stream
                                                .launch_builder(&kernels.im2col_chunk)
                                                .arg(&x_b)
                                                .arg(&mut col_mut)
                                                .arg(&params)
                                                .launch(cfg)?;
                                        }
                                    }
                                    let col_view = im2col_buf.slice(0..col_elems);
                                    let mut y_chunk = y_b.slice_mut(p_start..);
                                    cublas.gemm_ex(
                                        RowMajorGemmConfig {
                                            trans_a: false,
                                            trans_b: false,
                                            m: c_out_usize,
                                            n: p_count,
                                            k: k_col_usize,
                                            lda: k_col_usize,
                                            ldb: p_count,
                                            ldc: hw_out,
                                            alpha: 1.0,
                                            beta: 0.0,
                                        },
                                        &w_f16,
                                        &col_view,
                                        &mut y_chunk,
                                    )?;
                                    p_start += p_count;
                                }
                            }
                            if let Some(bias) = b_f16.as_ref() {
                                launch_add_bias_chw(
                                    &stream,
                                    &kernels.add_bias_chw,
                                    &mut out_f16,
                                    bias,
                                    *n,
                                    *c_out,
                                    hw_out as u64,
                                )?;
                            }
                        }
                        ConvPlan::General(params) => {
                            let (b_ptr, _rec_b) = match b_f16.as_ref() {
                                Some(bv) => {
                                    let (p, r) = bv.device_ptr(&stream);
                                    (p, Some(r))
                                }
                                None => (0u64, None),
                            };
                            let total = (params.n as u64)
                                * (params.c_out as u64)
                                * (params.h_out as u64)
                                * (params.w_out as u64);
                            let cfg = launch_1d(total);
                            unsafe {
                                stream
                                    .launch_builder(&kernels.conv2d_general)
                                    .arg(&x_f16)
                                    .arg(&w_f16)
                                    .arg(&b_ptr)
                                    .arg(&mut out_f16)
                                    .arg(params)
                                    .launch(cfg)?;
                            }
                        }
                    }
                    Ok(())
                })?;
            }
            OpKind::GlobalAvgPool { nc, spatial } => {
                let x_id = node.inputs[0].context("GlobalAveragePool missing X")?;
                let func = &self.kernels.global_avg_pool;
                let (nc, spatial) = (*nc, *spatial);
                self.arena.with_output(out_id, |reads, out| {
                    let x_f16 = reads.view(x_id)?.as_f16()?;
                    let mut out_f16 = out.as_f16_mut()?;
                    let cfg = LaunchConfig {
                        grid_dim: (nc, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    unsafe {
                        stream
                            .launch_builder(func)
                            .arg(&x_f16)
                            .arg(&mut out_f16)
                            .arg(&nc)
                            .arg(&spatial)
                            .launch(cfg)?;
                    }
                    Ok(())
                })?;
            }
            OpKind::Resize { identity, params } => {
                let x_id = node.inputs[0].context("Resize missing X")?;
                let func = &self.kernels.resize;
                let (identity, params) = (*identity, *params);
                self.arena.with_output(out_id, |reads, out| {
                    let x_f16 = reads.view(x_id)?.as_f16()?;
                    let mut out_f16 = out.as_f16_mut()?;
                    if identity {
                        stream.memcpy_dtod(&x_f16, &mut out_f16)?;
                    } else {
                        let hw_out = (params.h_out as u32) * (params.w_out as u32);
                        let grid_x = hw_out.div_ceil(32).max(1);
                        let grid_y = params.c.div_ceil(8).clamp(1, 8);
                        let cfg = LaunchConfig {
                            grid_dim: (grid_x, grid_y, params.n),
                            block_dim: (32, 8, 1),
                            shared_mem_bytes: 0,
                        };
                        unsafe {
                            stream
                                .launch_builder(func)
                                .arg(&x_f16)
                                .arg(&mut out_f16)
                                .arg(&params)
                                .launch(cfg)?;
                        }
                    }
                    Ok(())
                })?;
            }
            OpKind::GridSample(params) => {
                let x_id = node.inputs[0].context("GridSample missing X")?;
                let g_id = node.inputs[1].context("GridSample missing grid")?;
                let func = &self.kernels.grid_sample;
                let params = *params;
                self.arena.with_output(out_id, |reads, out| {
                    let x_f16 = reads.view(x_id)?.as_f16()?;
                    let g_f16 = reads.view(g_id)?.as_f16()?;
                    let mut out_f16 = out.as_f16_mut()?;
                    let hw_out = params.h_out * params.w_out;
                    let grid_x = hw_out.div_ceil(128).max(1);
                    let grid_y = if params.c >= 32 { 4 } else { 1 };
                    let cfg = LaunchConfig {
                        grid_dim: (grid_x, grid_y, params.n),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    unsafe {
                        stream
                            .launch_builder(func)
                            .arg(&x_f16)
                            .arg(&g_f16)
                            .arg(&mut out_f16)
                            .arg(&params)
                            .launch(cfg)?;
                    }
                    Ok(())
                })?;
            }
            OpKind::LayerNorm { rows, cols, eps } => {
                let x_id = node.inputs[0].context("LayerNorm missing X")?;
                let g_id = node.inputs.get(1).copied().flatten();
                let b_id = node.inputs.get(2).copied().flatten();
                let func = &self.kernels.layer_norm;
                let (rows, cols, eps) = (*rows, *cols, *eps);
                self.arena.with_output(out_id, |reads, out| {
                    let x_f16 = reads.view(x_id)?.as_f16()?;
                    let g_f16 = g_id.map(|id| reads.view(id)?.as_f16()).transpose()?;
                    let b_f16 = b_id.map(|id| reads.view(id)?.as_f16()).transpose()?;
                    let (g_ptr, _rec_g) = match g_f16.as_ref() {
                        Some(v) => {
                            let (p, r) = v.device_ptr(&stream);
                            (p, Some(r))
                        }
                        None => (0u64, None),
                    };
                    let (b_ptr, _rec_b) = match b_f16.as_ref() {
                        Some(v) => {
                            let (p, r) = v.device_ptr(&stream);
                            (p, Some(r))
                        }
                        None => (0u64, None),
                    };
                    let mut out_f16 = out.as_f16_mut()?;
                    let cfg = LaunchConfig {
                        grid_dim: (rows, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    unsafe {
                        stream
                            .launch_builder(func)
                            .arg(&x_f16)
                            .arg(&g_ptr)
                            .arg(&b_ptr)
                            .arg(&mut out_f16)
                            .arg(&rows)
                            .arg(&cols)
                            .arg(&eps)
                            .launch(cfg)?;
                    }
                    Ok(())
                })?;
            }
            OpKind::Softmax { rows, cols } => {
                let x_id = node.inputs[0].context("Softmax missing X")?;
                let warp_fn = &self.kernels.softmax_warp;
                let block_fn = &self.kernels.softmax_block;
                let (rows, cols) = (*rows, *cols);
                self.arena.with_output(out_id, |reads, out| {
                    let x_f16 = reads.view(x_id)?.as_f16()?;
                    let mut out_f16 = out.as_f16_mut()?;
                    if cols <= 256 {
                        let cfg = launch_warp_rows(rows);
                        unsafe {
                            stream
                                .launch_builder(warp_fn)
                                .arg(&x_f16)
                                .arg(&mut out_f16)
                                .arg(&rows)
                                .arg(&cols)
                                .launch(cfg)?;
                        }
                    } else {
                        let cfg = LaunchConfig {
                            grid_dim: (u32::try_from(rows)?, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        unsafe {
                            stream
                                .launch_builder(block_fn)
                                .arg(&x_f16)
                                .arg(&mut out_f16)
                                .arg(&rows)
                                .arg(&cols)
                                .launch(cfg)?;
                        }
                    }
                    Ok(())
                })?;
            }
            OpKind::Gemm {
                trans_a,
                trans_b,
                alpha,
                beta,
            } => {
                let a_id = node.inputs[0].context("Gemm missing A")?;
                let b_id = node.inputs[1].context("Gemm missing B")?;
                let c_id = node.inputs.get(2).copied().flatten();
                let cublas = &self.cublas;
                let add_bias_fn = &self.kernels.add_bias_1d_inplace;
                let (trans_a, trans_b, alpha, beta) = (*trans_a, *trans_b, *alpha, *beta);

                self.arena.with_output(out_id, |reads, out| {
                    let a = reads.view(a_id)?;
                    let b = reads.view(b_id)?;
                    match c_id {
                        Some(cid) if beta != 0.0 => {
                            let c = reads.view(cid)?;
                            if c.shape() == out.shape() {
                                cublas.gemm(&a, &b, Some(&c), out, trans_a, trans_b, alpha, beta)?;
                            } else {
                                ensure!(
                                    (beta - 1.0).abs() < 1e-6,
                                    "Gemm 1D bias with beta={beta} != 1.0 not supported"
                                );
                                let os = out.tensor_shape();
                                let out_s = os.as_slice();
                                ensure!(
                                    out_s.len() == 2
                                        && (c.shape() == [out_s[1]] || c.shape() == [1, out_s[1]]),
                                    "unsupported Gemm bias shape {:?} for out {:?}",
                                    c.shape(),
                                    out_s
                                );
                                cublas.gemm(&a, &b, None, out, trans_a, trans_b, alpha, 0.0)?;
                                let rows = out_s[0] as u64;
                                let cols = out_s[1] as u32;
                                let c_f16 = c.as_f16()?;
                                let mut out_f16 = out.as_f16_mut()?;
                                let elems = if (cols & 1) == 0 {
                                    rows * (cols as u64 / 2)
                                } else {
                                    rows * cols as u64
                                };
                                let cfg = launch_1d(elems);
                                unsafe {
                                    stream
                                        .launch_builder(add_bias_fn)
                                        .arg(&mut out_f16)
                                        .arg(&c_f16)
                                        .arg(&rows)
                                        .arg(&cols)
                                        .launch(cfg)?;
                                }
                            }
                        }
                        _ => {
                            cublas.gemm(&a, &b, None, out, trans_a, trans_b, alpha, 0.0)?;
                        }
                    }
                    Ok(())
                })?;
            }
            OpKind::MatMul => {
                let a_id = node.inputs[0].context("MatMul missing A")?;
                let b_id = node.inputs[1].context("MatMul missing B")?;
                let cublas = &self.cublas;
                self.arena.with_output(out_id, |reads, out| {
                    let a = reads.view(a_id)?;
                    let b = reads.view(b_id)?;
                    cublas.matmul(&a, &b, out)
                })?;
            }
            OpKind::Unary { op, n } => {
                let x_id = node.inputs[0].context("Unary missing X")?;
                let func = &self.kernels.ewise_unary;
                let (op, n) = (*op, *n);
                self.arena.with_output(out_id, |reads, out| {
                    let x_f16 = reads.view(x_id)?.as_f16()?;
                    let mut out_f16 = out.as_f16_mut()?;
                    let cfg = launch_h2_1d(n);
                    unsafe {
                        stream
                            .launch_builder(func)
                            .arg(&x_f16)
                            .arg(&mut out_f16)
                            .arg(&n)
                            .arg(&op)
                            .launch(cfg)?;
                    }
                    Ok(())
                })?;
            }
            OpKind::Binary { op, plan } => {
                let a_id = node.inputs[0].context("Binary missing lhs")?;
                let b_id = node.inputs[1].context("Binary missing rhs")?;
                let op = *op;
                let kernels = &self.kernels;
                self.arena.with_output(out_id, |reads, out| match plan {
                    BinaryPlan::SameShape { n } => {
                        let a_f16 = reads.view(a_id)?.as_f16()?;
                        let b_f16 = reads.view(b_id)?.as_f16()?;
                        let mut out_f16 = out.as_f16_mut()?;
                        let cfg = launch_h2_1d(*n);
                        unsafe {
                            stream
                                .launch_builder(&kernels.ewise_binary_same)
                                .arg(&a_f16)
                                .arg(&b_f16)
                                .arg(&mut out_f16)
                                .arg(n)
                                .arg(&op)
                                .launch(cfg)?;
                        }
                        Ok(())
                    }
                    BinaryPlan::ScalarRhs { n, scalar } => {
                        let a_f16 = reads.view(a_id)?.as_f16()?;
                        let mut out_f16 = out.as_f16_mut()?;
                        let scalar_lhs = 0u32;
                        let cfg = launch_h2_1d(*n);
                        unsafe {
                            stream
                                .launch_builder(&kernels.ewise_binary_scalar)
                                .arg(&a_f16)
                                .arg(&mut out_f16)
                                .arg(n)
                                .arg(scalar)
                                .arg(&op)
                                .arg(&scalar_lhs)
                                .launch(cfg)?;
                        }
                        Ok(())
                    }
                    BinaryPlan::ScalarLhs { n, scalar } => {
                        let b_f16 = reads.view(b_id)?.as_f16()?;
                        let mut out_f16 = out.as_f16_mut()?;
                        let scalar_lhs = 1u32;
                        let cfg = launch_h2_1d(*n);
                        unsafe {
                            stream
                                .launch_builder(&kernels.ewise_binary_scalar)
                                .arg(&b_f16)
                                .arg(&mut out_f16)
                                .arg(n)
                                .arg(scalar)
                                .arg(&op)
                                .arg(&scalar_lhs)
                                .launch(cfg)?;
                        }
                        Ok(())
                    }
                    BinaryPlan::Bias1D { rows, cols } => {
                        let a_f16 = reads.view(a_id)?.as_f16()?;
                        let b_f16 = reads.view(b_id)?.as_f16()?;
                        let mut out_f16 = out.as_f16_mut()?;
                        stream.memcpy_dtod(&a_f16, &mut out_f16)?;
                        let elems = if (cols & 1) == 0 {
                            rows * (*cols as u64 / 2)
                        } else {
                            rows * *cols as u64
                        };
                        let cfg = launch_1d(elems);
                        unsafe {
                            stream
                                .launch_builder(&kernels.add_bias_1d_inplace)
                                .arg(&mut out_f16)
                                .arg(&b_f16)
                                .arg(rows)
                                .arg(cols)
                                .launch(cfg)?;
                        }
                        Ok(())
                    }
                    BinaryPlan::Broadcast(params) => {
                        let a_f16 = reads.view(a_id)?.as_f16()?;
                        let b_f16 = reads.view(b_id)?.as_f16()?;
                        let mut out_f16 = out.as_f16_mut()?;
                        let nd = params.ndim as usize;
                        let last = nd.saturating_sub(1);
                        let can_h2 = nd > 0
                            && params.total / 2 <= u32::MAX as u64
                            && (params.out_dims[last] & 1) == 0
                            && params.a_strides[last] <= 1
                            && params.b_strides[last] <= 1
                            && (params.a_strides[last] == 0
                                || (0..last).all(|d| (params.a_strides[d] & 1) == 0))
                            && (params.b_strides[last] == 0
                                || (0..last).all(|d| (params.b_strides[d] & 1) == 0));
                        if can_h2 {
                            let mut h2_params = *params;
                            h2_params.out_dims[last] >>= 1;
                            h2_params.total >>= 1;
                            let cfg = launch_1d(h2_params.total);
                            unsafe {
                                stream
                                    .launch_builder(&kernels.ewise_binary_broadcast_h2)
                                    .arg(&a_f16)
                                    .arg(&b_f16)
                                    .arg(&mut out_f16)
                                    .arg(&h2_params)
                                    .launch(cfg)?;
                            }
                        } else {
                            let cfg = launch_1d(params.total);
                            unsafe {
                                stream
                                    .launch_builder(&kernels.ewise_binary_broadcast)
                                    .arg(&a_f16)
                                    .arg(&b_f16)
                                    .arg(&mut out_f16)
                                    .arg(params)
                                    .launch(cfg)?;
                            }
                        }
                        Ok(())
                    }
                })?;
            }
            OpKind::StridedCopy(params) => {
                let x_id = node.inputs[0].context("StridedCopy missing input")?;
                let copy_fn = &self.kernels.strided_copy;
                let copy_h2_fn = &self.kernels.strided_copy_h2;
                let params = *params;
                self.arena.with_output(out_id, |reads, out| {
                    let x_f16 = reads.view(x_id)?.as_f16()?;
                    let mut out_f16 = out.as_f16_mut()?;
                    launch_strided_copy(&stream, copy_fn, copy_h2_fn, &x_f16, &mut out_f16, params)
                })?;
            }
            OpKind::Pad(params) => {
                let x_id = node.inputs[0].context("Pad missing input")?;
                let copy_fn = &self.kernels.strided_copy;
                let copy_h2_fn = &self.kernels.strided_copy_h2;
                let params = *params;
                self.arena.with_output(out_id, |reads, out| {
                    stream.memset_zeros(out.as_bytes_mut())?;
                    let x_f16 = reads.view(x_id)?.as_f16()?;
                    let mut out_f16 = out.as_f16_mut()?;
                    launch_strided_copy(&stream, copy_fn, copy_h2_fn, &x_f16, &mut out_f16, params)
                })?;
            }
            OpKind::Concat(pieces) => {
                let copy_fn = &self.kernels.strided_copy;
                let copy_h2_fn = &self.kernels.strided_copy_h2;
                self.arena.with_output(out_id, |reads, out| {
                    let mut out_f16 = out.as_f16_mut()?;
                    for piece in pieces {
                        let x_f16 = reads.view(piece.input_id)?.as_f16()?;
                        if let Some((dst_off, elems)) = piece.contig_byte_offset {
                            let mut dst_slice = out_f16.slice_mut(dst_off..dst_off + elems);
                            stream.memcpy_dtod(&x_f16, &mut dst_slice)?;
                        } else {
                            launch_strided_copy(
                                &stream,
                                copy_fn,
                                copy_h2_fn,
                                &x_f16,
                                &mut out_f16,
                                piece.params,
                            )?;
                        }
                    }
                    Ok(())
                })?;
            }
        }
        Ok(())
    }
}

// ============================================================================
// Compile-time Node Lowering & Zero-Copy Hazard Analysis
// ============================================================================

fn compile_nodes(arena: &StaticArena, batch_plan: &BatchPlan) -> Result<Vec<CompiledNode>> {
    let mut last_node_map: HashMap<TensorId, isize> = HashMap::new();
    for (name, meta) in &batch_plan.arena.tensors {
        if let Ok(id) = arena.tensor_id(name) {
            last_node_map.insert(id, meta.last_node);
        }
    }

    let mut meta_records: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut is_meta = vec![false; batch_plan.nodes.len()];
    let mut effective_shapes: Vec<TensorShape> = (0..arena.num_tensors())
        .map(|i| arena.base_slot(TensorId(i)).unwrap().shape)
        .collect();

    struct OutRange {
        start: usize,
        end: usize,
    }
    let out_ranges: Vec<OutRange> = batch_plan
        .nodes
        .iter()
        .map(|n| {
            let o = &n.outputs[0];
            let id = arena.tensor_id(&o.name)?;
            let slot = arena.base_slot(id)?;
            Ok(OutRange {
                start: slot.offset,
                end: slot.offset + slot.nbytes,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let mut compiled = Vec::with_capacity(batch_plan.nodes.len());

    for (idx, n) in batch_plan.nodes.iter().enumerate() {
        ensure!(
            n.outputs.len() == 1,
            "node {} ({}) expected 1 output, got {}",
            n.id,
            n.op_type,
            n.outputs.len()
        );
        let out_id = arena.tensor_id(&n.outputs[0].name)?;
        let out_shape = arena.base_slot(out_id)?.shape;
        let out_last = last_node_map.get(&out_id).copied().unwrap_or(n.id as isize);

        let mut inputs = Vec::with_capacity(n.inputs.len());
        for inp in &n.inputs {
            match (&inp.kind, &inp.name) {
                (InputKind::None, _) | (_, None) => inputs.push(None),
                (_, Some(name)) => inputs.push(Some(arena.tensor_id(name)?)),
            }
        }

        let kind = match n.op_type.as_str() {
            "Conv" => {
                let x_id = inputs[0].context("Conv missing X")?;
                let w_id = inputs[1].context("Conv missing W")?;
                let b_id = inputs.get(2).copied().flatten();
                let xs = effective_shapes[x_id.0];
                let ws = effective_shapes[w_id.0];
                let os = out_shape;
                ensure!(xs.ndim() == 4 && ws.ndim() == 4 && os.ndim() == 4);
                let strides = parse_u32_pair(&n.attrs, "strides", [1, 1])?;
                let pads = parse_u32_quad(&n.attrs, "pads", [0, 0, 0, 0])?;
                let dilations = parse_u32_pair(&n.attrs, "dilations", [1, 1])?;
                let group = n.attrs.get("group").and_then(|v| v.as_u64()).unwrap_or(1) as u32;
                ensure!(
                    pads[0] == pads[2] && pads[1] == pads[3],
                    "asymmetric Conv pads {:?} not supported",
                    pads
                );
                let x_s = xs.as_slice();
                let w_s = ws.as_slice();
                let o_s = os.as_slice();
                let kh = w_s[2] as u32;
                let kw = w_s[3] as u32;

                if group == 1
                    && kh == 1
                    && kw == 1
                    && strides == [1, 1]
                    && pads == [0, 0, 0, 0]
                    && dilations == [1, 1]
                {
                    OpKind::Conv(ConvPlan::OneByOne {
                        n: x_s[0] as u32,
                        c_in: x_s[1] as u32,
                        c_out: w_s[0] as u32,
                        hw: (o_s[2] * o_s[3]) as u64,
                    })
                } else if group == 1 && x_s[1] >= 16 {
                    OpKind::Conv(ConvPlan::Im2ColGemm {
                        n: x_s[0] as u32,
                        c_in: x_s[1] as u32,
                        h_in: x_s[2] as u32,
                        w_in: x_s[3] as u32,
                        c_out: w_s[0] as u32,
                        h_out: o_s[2] as u32,
                        w_out: o_s[3] as u32,
                        kh,
                        kw,
                        stride_h: strides[0],
                        stride_w: strides[1],
                        pad_top: pads[0],
                        pad_left: pads[1],
                        dil_h: dilations[0],
                        dil_w: dilations[1],
                        k_col: (x_s[1] as u32) * kh * kw,
                    })
                } else {
                    OpKind::Conv(ConvPlan::General(Conv2dGeneralParams {
                        n: x_s[0] as u32,
                        c_in: x_s[1] as u32,
                        h_in: x_s[2] as u32,
                        w_in: x_s[3] as u32,
                        c_out: w_s[0] as u32,
                        h_out: o_s[2] as u32,
                        w_out: o_s[3] as u32,
                        kh,
                        kw,
                        stride_h: strides[0],
                        stride_w: strides[1],
                        pad_top: pads[0],
                        pad_left: pads[1],
                        dil_h: dilations[0],
                        dil_w: dilations[1],
                        group,
                        has_bias: u32::from(b_id.is_some()),
                        _pad: 0,
                    }))
                }
            }
            "GlobalAveragePool" => {
                let x_id = inputs[0].context("GlobalAveragePool missing X")?;
                let xs = effective_shapes[x_id.0];
                let x_s = xs.as_slice();
                ensure!(x_s.len() == 4);
                OpKind::GlobalAvgPool {
                    nc: (x_s[0] * x_s[1]) as u32,
                    spatial: (x_s[2] * x_s[3]) as u64,
                }
            }
            "Resize" => {
                let x_id = inputs[0].context("Resize missing X")?;
                let xs = effective_shapes[x_id.0];
                let x_s = xs.as_slice();
                let o_s = out_shape.as_slice();
                ensure!(x_s.len() == 4 && o_s.len() == 4);
                let mode_str = n.attrs.get("mode").and_then(|v| v.as_str()).unwrap_or("nearest");
                let mode = match mode_str {
                    "linear" => 0,
                    "nearest" => 1,
                    other => bail!("unsupported Resize mode `{other}`"),
                };
                let coord_str = n
                    .attrs
                    .get("coordinate_transformation_mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or("half_pixel");
                let coord_mode = match coord_str {
                    "half_pixel" => 0,
                    "align_corners" => 1,
                    "asymmetric" => 2,
                    other => bail!("unsupported Resize coordinate_transformation_mode `{other}`"),
                };
                let near_str = n
                    .attrs
                    .get("nearest_mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or("round_prefer_floor");
                let nearest_mode = match near_str {
                    "floor" => 0,
                    "round_prefer_floor" => 1,
                    "ceil" => 2,
                    other => bail!("unsupported Resize nearest_mode `{other}`"),
                };
                OpKind::Resize {
                    identity: x_s == o_s,
                    params: ResizeParams {
                        n: x_s[0] as u32,
                        c: x_s[1] as u32,
                        h_in: x_s[2] as u32,
                        w_in: x_s[3] as u32,
                        h_out: o_s[2] as u32,
                        w_out: o_s[3] as u32,
                        mode,
                        coord_mode,
                        nearest_mode,
                        _pad: 0,
                    },
                }
            }
            "GridSample" => {
                let x_id = inputs[0].context("GridSample missing X")?;
                let g_id = inputs[1].context("GridSample missing grid")?;
                let xs = effective_shapes[x_id.0];
                let gs = effective_shapes[g_id.0];
                let x_s = xs.as_slice();
                let g_s = gs.as_slice();
                let o_s = out_shape.as_slice();
                ensure!(x_s.len() == 4 && g_s.len() == 4 && o_s.len() == 4 && g_s[3] == 2);
                let align_corners = n
                    .attrs
                    .get("align_corners")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0) as u32;
                let mode = n.attrs.get("mode").and_then(|v| v.as_str()).unwrap_or("bilinear");
                let pad_mode = n
                    .attrs
                    .get("padding_mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or("zeros");
                ensure!(mode == "bilinear", "unsupported GridSample mode `{mode}`");
                ensure!(
                    pad_mode == "zeros",
                    "unsupported GridSample padding_mode `{pad_mode}`"
                );
                OpKind::GridSample(GridSampleParams {
                    n: x_s[0] as u32,
                    c: x_s[1] as u32,
                    h_in: x_s[2] as u32,
                    w_in: x_s[3] as u32,
                    h_out: o_s[2] as u32,
                    w_out: o_s[3] as u32,
                    align_corners,
                    _pad: 0,
                })
            }
            "LayerNormalization" => {
                let x_id = inputs[0].context("LayerNorm missing X")?;
                let xs = effective_shapes[x_id.0];
                let axis = n.attrs.get("axis").and_then(|v| v.as_i64()).unwrap_or(-1);
                let norm_axis = normalize_axis(axis, xs.ndim())?;
                ensure!(norm_axis == xs.ndim() - 1, "LayerNorm axis != last");
                let cols = xs.as_slice()[norm_axis] as u32;
                let rows = (xs.numel() / cols as usize) as u32;
                let eps = n.attrs.get("epsilon").and_then(|v| v.as_f64()).unwrap_or(1e-5) as f32;
                OpKind::LayerNorm { rows, cols, eps }
            }
            "Softmax" => {
                let x_id = inputs[0].context("Softmax missing X")?;
                let xs = effective_shapes[x_id.0];
                let axis = n.attrs.get("axis").and_then(|v| v.as_i64()).unwrap_or(-1);
                let norm_axis = normalize_axis(axis, xs.ndim())?;
                ensure!(norm_axis == xs.ndim() - 1, "Softmax axis != last");
                let cols = xs.as_slice()[norm_axis] as u32;
                let rows = (xs.numel() / cols as usize) as u64;
                OpKind::Softmax { rows, cols }
            }
            "Gemm" => OpKind::Gemm {
                trans_a: n.attrs.get("transA").and_then(|v| v.as_i64()).unwrap_or(0) != 0,
                trans_b: n.attrs.get("transB").and_then(|v| v.as_i64()).unwrap_or(0) != 0,
                alpha: n.attrs.get("alpha").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                beta: n.attrs.get("beta").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
            },
            "MatMul" => OpKind::MatMul,
            "Add" | "Mul" | "Sub" | "Div" => {
                let op = match n.op_type.as_str() {
                    "Add" => 0,
                    "Mul" => 1,
                    "Sub" => 2,
                    _ => 3,
                };
                let a_id = inputs[0].context("Binary missing lhs")?;
                let b_id = inputs[1].context("Binary missing rhs")?;
                let a_s = effective_shapes[a_id.0].as_slice();
                let b_s = effective_shapes[b_id.0].as_slice();
                let o_s = out_shape.as_slice();
                let total = out_shape.numel() as u64;

                let plan = if a_s == b_s && a_s == o_s {
                    BinaryPlan::SameShape { n: total }
                } else if let Some(sb) = arena.const_f16_scalar(b_id) {
                    if a_s == o_s {
                        BinaryPlan::ScalarRhs {
                            n: total,
                            scalar: sb.to_f32(),
                        }
                    } else {
                        BinaryPlan::Broadcast(build_broadcast_binary_params(o_s, a_s, b_s, op)?)
                    }
                } else if let Some(sa) = arena.const_f16_scalar(a_id) {
                    if b_s == o_s {
                        BinaryPlan::ScalarLhs {
                            n: total,
                            scalar: sa.to_f32(),
                        }
                    } else {
                        BinaryPlan::Broadcast(build_broadcast_binary_params(o_s, a_s, b_s, op)?)
                    }
                } else if op == 0 && b_s.len() == 1 && !o_s.is_empty() && b_s[0] == *o_s.last().unwrap() && a_s == o_s {
                    let cols = b_s[0] as u32;
                    let rows = total / cols as u64;
                    BinaryPlan::Bias1D { rows, cols }
                } else {
                    BinaryPlan::Broadcast(build_broadcast_binary_params(o_s, a_s, b_s, op)?)
                };
                OpKind::Binary { op, plan }
            }
            "Erf" | "Relu" | "Sigmoid" => {
                let op = match n.op_type.as_str() {
                    "Erf" => 0,
                    "Relu" => 1,
                    _ => 2,
                };
                OpKind::Unary {
                    op,
                    n: out_shape.numel() as u64,
                }
            }
            "Transpose" => {
                let x_id = inputs[0].context("Transpose missing X")?;
                let xs = effective_shapes[x_id.0];
                let perm = n
                    .attrs
                    .get("perm")
                    .and_then(|v| v.as_array())
                    .context("Transpose missing perm")?
                    .iter()
                    .map(|x| x.as_u64().context("invalid perm").map(|u| u as usize))
                    .collect::<Result<Vec<_>>>()?;
                ensure!(perm.len() == xs.ndim() && out_shape.ndim() == xs.ndim());
                let in_strides = xs.contiguous_strides();
                let out_strides = out_shape.contiguous_strides();
                let mut src_s = [0i64; MAX_DIMS];
                let mut dst_s = [0i64; MAX_DIMS];
                let mut dims = [0u32; MAX_DIMS];
                for d in 0..out_shape.ndim() {
                    dims[d] = out_shape.as_slice()[d] as u32;
                    src_s[d] = in_strides[perm[d]] as i64;
                    dst_s[d] = out_strides[d] as i64;
                }
                OpKind::StridedCopy(StridedCopyParams {
                    dims,
                    src_strides: src_s,
                    dst_strides: dst_s,
                    src_offset: 0,
                    dst_offset: 0,
                    total: out_shape.numel() as u64,
                    ndim: out_shape.ndim() as u32,
                    _pad: 0,
                })
            }
            "Gather" => {
                let x_id = inputs[0].context("Gather missing X")?;
                let idx_id = inputs[1].context("Gather missing indices")?;
                let idx_vals = arena.const_i64(idx_id)?;
                ensure!(idx_vals.len() == 1, "only scalar Gather supported");
                let xs = effective_shapes[x_id.0];
                let axis = n.attrs.get("axis").and_then(|v| v.as_i64()).unwrap_or(0);
                let ax = normalize_axis(axis, xs.ndim())?;
                let dim_len = xs.as_slice()[ax] as i64;
                let mut coord = idx_vals[0];
                if coord < 0 {
                    coord += dim_len;
                }
                ensure!(coord >= 0 && coord < dim_len);
                let in_strides = xs.contiguous_strides();
                let out_strides = out_shape.contiguous_strides();
                let mut dims = [0u32; MAX_DIMS];
                let mut src_s = [0i64; MAX_DIMS];
                let mut dst_s = [0i64; MAX_DIMS];
                let mut od = 0usize;
                for d in 0..xs.ndim() {
                    if d == ax {
                        continue;
                    }
                    dims[od] = xs.as_slice()[d] as u32;
                    src_s[od] = in_strides[d] as i64;
                    dst_s[od] = out_strides[od] as i64;
                    od += 1;
                }
                OpKind::StridedCopy(StridedCopyParams {
                    dims,
                    src_strides: src_s,
                    dst_strides: dst_s,
                    src_offset: (coord as u64) * (in_strides[ax] as u64),
                    dst_offset: 0,
                    total: out_shape.numel() as u64,
                    ndim: out_shape.ndim() as u32,
                    _pad: 0,
                })
            }
            "Slice" => {
                let x_id = inputs[0].context("Slice missing X")?;
                let starts = arena.const_i64(inputs[1].context("Slice missing starts")?)?;
                let ends = arena.const_i64(inputs[2].context("Slice missing ends")?)?;
                let axes = inputs.get(3).copied().flatten().map(|id| arena.const_i64(id)).transpose()?;
                let steps = inputs.get(4).copied().flatten().map(|id| arena.const_i64(id)).transpose()?;
                let xs = effective_shapes[x_id.0];
                let rank = xs.ndim();
                let in_dims = xs.as_slice();
                let in_strides = xs.contiguous_strides();
                let out_strides = out_shape.contiguous_strides();

                let mut ax_start = [0i64; MAX_DIMS];
                let mut ax_step = [1i64; MAX_DIMS];
                let mut ax_len = [0usize; MAX_DIMS];
                ax_len[..rank].copy_from_slice(in_dims);

                for idx_k in 0..starts.len() {
                    let raw_ax = axes.map(|v| v[idx_k]).unwrap_or(idx_k as i64);
                    let d = normalize_axis(raw_ax, rank)?;
                    let dim = in_dims[d] as i64;
                    let step = steps.map(|v| v[idx_k]).unwrap_or(1);
                    let mut s = starts[idx_k];
                    let mut e = ends[idx_k];
                    if s < 0 {
                        s += dim;
                    }
                    if e < 0 {
                        e += dim;
                    }
                    if step > 0 {
                        s = s.clamp(0, dim);
                        e = e.clamp(0, dim);
                        ax_len[d] = if e > s { ((e - s + step - 1) / step) as usize } else { 0 };
                    } else {
                        s = s.clamp(0, dim - 1);
                        e = e.clamp(-1, dim - 1);
                        ax_len[d] = if s > e { ((s - e + (-step) - 1) / (-step)) as usize } else { 0 };
                    }
                    ax_start[d] = s;
                    ax_step[d] = step;
                }
                ensure!(&ax_len[..rank] == out_shape.as_slice());

                let mut src_offset = 0u64;
                let mut dims = [0u32; MAX_DIMS];
                let mut src_s = [0i64; MAX_DIMS];
                let mut dst_s = [0i64; MAX_DIMS];
                for d in 0..rank {
                    src_offset += (ax_start[d] as u64) * (in_strides[d] as u64);
                    dims[d] = ax_len[d] as u32;
                    src_s[d] = (in_strides[d] as i64) * ax_step[d];
                    dst_s[d] = out_strides[d] as i64;
                }
                OpKind::StridedCopy(StridedCopyParams {
                    dims,
                    src_strides: src_s,
                    dst_strides: dst_s,
                    src_offset,
                    dst_offset: 0,
                    total: out_shape.numel() as u64,
                    ndim: rank as u32,
                    _pad: 0,
                })
            }
            "Pad" => {
                let x_id = inputs[0].context("Pad missing X")?;
                let pads = arena.const_i64(inputs[1].context("Pad missing pads")?)?;
                ensure!(inputs.get(2).copied().flatten().is_none(), "Pad non-zero const_val unsupported");
                let xs = effective_shapes[x_id.0];
                let rank = xs.ndim();
                ensure!(pads.len() == rank * 2 && out_shape.ndim() == rank);
                let in_strides = xs.contiguous_strides();
                let out_strides = out_shape.contiguous_strides();
                let mut dst_offset = 0u64;
                let mut dims = [0u32; MAX_DIMS];
                let mut src_s = [0i64; MAX_DIMS];
                let mut dst_s = [0i64; MAX_DIMS];
                for d in 0..rank {
                    ensure!(pads[d] >= 0);
                    dst_offset += (pads[d] as u64) * (out_strides[d] as u64);
                    dims[d] = xs.as_slice()[d] as u32;
                    src_s[d] = in_strides[d] as i64;
                    dst_s[d] = out_strides[d] as i64;
                }
                OpKind::Pad(StridedCopyParams {
                    dims,
                    src_strides: src_s,
                    dst_strides: dst_s,
                    src_offset: 0,
                    dst_offset,
                    total: xs.numel() as u64,
                    ndim: rank as u32,
                    _pad: 0,
                })
            }
            "Concat" => {
                let axis = n.attrs.get("axis").and_then(|v| v.as_i64()).unwrap_or(0);
                let rank = out_shape.ndim();
                let ax = normalize_axis(axis, rank)?;
                let out_strides = out_shape.contiguous_strides();
                let mut axis_offset = 0usize;
                let mut pieces = Vec::with_capacity(inputs.len());
                for maybe_id in &inputs {
                    let in_id = maybe_id.context("Concat none input")?;
                    let xs = effective_shapes[in_id.0];
                    ensure!(xs.ndim() == rank, "Concat rank mismatch");
                    let in_strides = xs.contiguous_strides();
                    let mut dims = [0u32; MAX_DIMS];
                    let mut src_s = [0i64; MAX_DIMS];
                    let mut dst_s = [0i64; MAX_DIMS];
                    for d in 0..rank {
                        dims[d] = xs.as_slice()[d] as u32;
                        src_s[d] = in_strides[d] as i64;
                        dst_s[d] = out_strides[d] as i64;
                    }
                    let dst_offset = (axis_offset as u64) * (out_strides[ax] as u64);
                    // Contiguous in destination if all outer dims before `ax` have size 1.
                    let outer_is_one = out_shape.as_slice()[..ax].iter().all(|&d| d == 1);
                    let contig_byte_offset = if outer_is_one {
                        Some((dst_offset as usize, xs.numel()))
                    } else {
                        None
                    };
                    axis_offset += xs.as_slice()[ax];
                    pieces.push(ConcatPiece {
                        input_id: in_id,
                        params: StridedCopyParams {
                            dims,
                            src_strides: src_s,
                            dst_strides: dst_s,
                            src_offset: 0,
                            dst_offset,
                            total: xs.numel() as u64,
                            ndim: rank as u32,
                            _pad: 0,
                        },
                        contig_byte_offset,
                    });
                }
                ensure!(axis_offset == out_shape.as_slice()[ax]);
                OpKind::Concat(pieces)
            }
            "Reshape" | "Unsqueeze" | "Squeeze" | "Identity" => {
                let src_id = inputs[0].context("meta op missing input 0")?;
                let target_shape = out_shape;
                let last = (out_last as usize).min(batch_plan.nodes.len() - 1);
                is_meta[idx] = true;
                meta_records.push((idx, src_id.0, out_id.0, last));
                effective_shapes[out_id.0] = target_shape;

                OpKind::ZeroCopyMeta {
                    target_shape,
                    needs_relocate: false,
                }
            }
            other => bail!("unsupported op_type `{other}` at node {} ({})", n.id, n.name),
        };

        effective_shapes[out_id.0] = out_shape;
        compiled.push(CompiledNode {
            id: n.id,
            op_type: n.op_type.clone(),
            kind,
            inputs,
            output: out_id,
            output_last_node: out_last,
        });
    }

    // Fixed-point pass for ZeroCopyMeta relocation hazard detection.
    // A meta op that ends up relocating writes to its own `out_ranges[k]`,
    // so earlier meta ops whose aliased physical buffer overlaps `out_ranges[k]`
    // during their lifetime must also be relocated.
    let mut phys_of: Vec<TensorId> = (0..arena.num_tensors()).map(TensorId).collect();
    let mut node_relocates = vec![false; batch_plan.nodes.len()];
    loop {
        let mut changed = false;
        for &(idx, src_raw, out_raw, last) in &meta_records {
            let phys_id = phys_of[src_raw];
            let phys_slot = arena.base_slot(phys_id)?;
            let reloc = if phys_slot.region == BufferRegion::Weights {
                false
            } else {
                let p_s = phys_slot.offset;
                let p_e = p_s + phys_slot.nbytes;
                let mut overlaps = false;
                for k in (idx + 1)..=last {
                    if is_meta[k] && !node_relocates[k] {
                        continue;
                    }
                    let r = &out_ranges[k];
                    if !(p_e <= r.start || r.end <= p_s) {
                        overlaps = true;
                        break;
                    }
                }
                overlaps
            };
            let new_phys = if reloc { TensorId(out_raw) } else { phys_id };
            if phys_of[out_raw] != new_phys || node_relocates[idx] != reloc {
                phys_of[out_raw] = new_phys;
                node_relocates[idx] = reloc;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for &(idx, _, _, _) in &meta_records {
        if let OpKind::ZeroCopyMeta { needs_relocate, .. } = &mut compiled[idx].kind {
            *needs_relocate = node_relocates[idx];
        }
    }

    Ok(compiled)
}

fn collect_autotune_jobs(arena: &StaticArena, nodes: &[CompiledNode]) -> Result<Vec<AutotuneGemmJob>> {
    let mut jobs = Vec::new();
    for node in nodes {
        match &node.kind {
            OpKind::Gemm { trans_a, trans_b, .. } => {
                let Some(a_id) = node.inputs.first().copied().flatten() else { continue };
                let Some(b_id) = node.inputs.get(1).copied().flatten() else { continue };
                let a_shape = arena.base_slot(a_id)?.shape;
                let b_shape = arena.base_slot(b_id)?.shape;
                let a_s = a_shape.as_slice();
                let b_s = b_shape.as_slice();
                if a_s.len() != 2 || b_s.len() != 2 { continue; }
                let (m, k_a) = if *trans_a { (a_s[1], a_s[0]) } else { (a_s[0], a_s[1]) };
                let (k_b, n) = if *trans_b { (b_s[1], b_s[0]) } else { (b_s[0], b_s[1]) };
                if k_a != k_b { continue; }
                jobs.push(AutotuneGemmJob {
                    batched: false,
                    cfg: RowMajorGemmConfig {
                        trans_a: *trans_a,
                        trans_b: *trans_b,
                        m,
                        n,
                        k: k_a,
                        lda: a_s[1],
                        ldb: b_s[1],
                        ldc: n,
                        alpha: 1.0,
                        beta: 0.0,
                    },
                    batch_count: 1,
                    stride_a: 0,
                    stride_b: 0,
                    stride_c: 0,
                });
            }
            OpKind::MatMul => {
                let Some(a_id) = node.inputs.first().copied().flatten() else { continue };
                let Some(b_id) = node.inputs.get(1).copied().flatten() else { continue };
                let a_shape = arena.base_slot(a_id)?.shape;
                let b_shape = arena.base_slot(b_id)?.shape;
                let a_s = a_shape.as_slice();
                let b_s = b_shape.as_slice();
                if a_s.len() < 2 || b_s.len() < 2 { continue; }
                let m = a_s[a_s.len() - 2];
                let k = a_s[a_s.len() - 1];
                let n = b_s[b_s.len() - 1];
                let a_b = &a_s[..a_s.len() - 2];
                let b_b = &b_s[..b_s.len() - 2];
                if b_b.is_empty() {
                    let ba: usize = a_b.iter().product();
                    jobs.push(AutotuneGemmJob {
                        batched: false,
                        cfg: RowMajorGemmConfig {
                            trans_a: false,
                            trans_b: false,
                            m: ba * m,
                            n,
                            k,
                            lda: k,
                            ldb: n,
                            ldc: n,
                            alpha: 1.0,
                            beta: 0.0,
                        },
                        batch_count: 1,
                        stride_a: 0,
                        stride_b: 0,
                        stride_c: 0,
                    });
                } else if a_b.is_empty() {
                    let bb: usize = b_b.iter().product();
                    jobs.push(AutotuneGemmJob {
                        batched: bb > 1,
                        cfg: RowMajorGemmConfig {
                            trans_a: false,
                            trans_b: false,
                            m,
                            n,
                            k,
                            lda: k,
                            ldb: n,
                            ldc: n,
                            alpha: 1.0,
                            beta: 0.0,
                        },
                        batch_count: bb,
                        stride_a: 0,
                        stride_b: k * n,
                        stride_c: m * n,
                    });
                } else if a_b == b_b {
                    let bcnt: usize = a_b.iter().product();
                    jobs.push(AutotuneGemmJob {
                        batched: bcnt > 1,
                        cfg: RowMajorGemmConfig {
                            trans_a: false,
                            trans_b: false,
                            m,
                            n,
                            k,
                            lda: k,
                            ldb: n,
                            ldc: n,
                            alpha: 1.0,
                            beta: 0.0,
                        },
                        batch_count: bcnt,
                        stride_a: m * k,
                        stride_b: k * n,
                        stride_c: m * n,
                    });
                }
            }
            OpKind::Conv(ConvPlan::OneByOne { c_in, c_out, hw, .. }) => {
                let m = *c_out as usize;
                let n = *hw as usize;
                let k = *c_in as usize;
                jobs.push(AutotuneGemmJob {
                    batched: false,
                    cfg: RowMajorGemmConfig {
                        trans_a: false,
                        trans_b: false,
                        m,
                        n,
                        k,
                        lda: k,
                        ldb: n,
                        ldc: n,
                        alpha: 1.0,
                        beta: 0.0,
                    },
                    batch_count: 1,
                    stride_a: 0,
                    stride_b: 0,
                    stride_c: 0,
                });
            }
            OpKind::Conv(ConvPlan::Im2ColGemm {
                c_out,
                h_out,
                w_out,
                k_col,
                ..
            }) => {
                let hw_out = (*h_out as usize) * (*w_out as usize);
                let k = *k_col as usize;
                let m = *c_out as usize;
                let p_count = (IM2COL_SCRATCH_ELEMS / k).max(1).min(hw_out);
                jobs.push(AutotuneGemmJob {
                    batched: false,
                    cfg: RowMajorGemmConfig {
                        trans_a: false,
                        trans_b: false,
                        m,
                        n: p_count,
                        k,
                        lda: k,
                        ldb: p_count,
                        ldc: hw_out,
                        alpha: 1.0,
                        beta: 0.0,
                    },
                    batch_count: 1,
                    stride_a: 0,
                    stride_b: 0,
                    stride_c: 0,
                });
            }
            _ => {}
        }
    }
    Ok(jobs)
}

// ============================================================================
// Launch & Stride Helpers
// ============================================================================

fn parse_u32_pair(attrs: &serde_json::Value, key: &str, default: [u32; 2]) -> Result<[u32; 2]> {
    match attrs.get(key).and_then(|v| v.as_array()) {
        Some(arr) => {
            ensure!(arr.len() == 2, "expected 2 ints for `{key}`");
            Ok([
                arr[0].as_u64().context("invalid u32")? as u32,
                arr[1].as_u64().context("invalid u32")? as u32,
            ])
        }
        None => Ok(default),
    }
}

fn parse_u32_quad(attrs: &serde_json::Value, key: &str, default: [u32; 4]) -> Result<[u32; 4]> {
    match attrs.get(key).and_then(|v| v.as_array()) {
        Some(arr) => {
            ensure!(arr.len() == 4, "expected 4 ints for `{key}`");
            Ok([
                arr[0].as_u64().context("invalid u32")? as u32,
                arr[1].as_u64().context("invalid u32")? as u32,
                arr[2].as_u64().context("invalid u32")? as u32,
                arr[3].as_u64().context("invalid u32")? as u32,
            ])
        }
        None => Ok(default),
    }
}

fn normalize_axis(axis: i64, rank: usize) -> Result<usize> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    ensure!(a >= 0 && a < r, "axis {axis} out of range for rank {rank}");
    Ok(a as usize)
}

fn launch_1d(elems: u64) -> LaunchConfig {
    const BLOCK: u64 = 256;
    let grid = elems.div_ceil(BLOCK).max(1) as u32;
    LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (BLOCK as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn launch_h2_1d(elems: u64) -> LaunchConfig {
    let h2_elems = (elems / 2).max(1);
    launch_1d(h2_elems)
}

fn launch_warp_rows(rows: u64) -> LaunchConfig {
    let grid = rows.div_ceil(8).max(1) as u32;
    LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn launch_add_bias_chw(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    y: &mut CudaViewMut<'_, half::f16>,
    bias: &CudaView<'_, half::f16>,
    n: u32,
    c: u32,
    hw: u64,
) -> Result<()> {
    let elems = if (hw & 1) == 0 {
        (n as u64) * (c as u64) * (hw >> 1)
    } else {
        (n as u64) * (c as u64) * hw
    };
    let cfg = launch_1d(elems);
    unsafe {
        stream
            .launch_builder(func)
            .arg(y)
            .arg(bias)
            .arg(&n)
            .arg(&c)
            .arg(&hw)
            .launch(cfg)?;
    }
    Ok(())
}

fn broadcast_strides(out_shape: &[usize], in_shape: &[usize]) -> Result<[u64; MAX_DIMS]> {
    let out_ndim = out_shape.len();
    let in_ndim = in_shape.len();
    ensure!(in_ndim <= out_ndim);
    let mut strides = [0u64; MAX_DIMS];
    let mut running = 1u64;
    let pad = out_ndim - in_ndim;
    for d in (0..out_ndim).rev() {
        if d < pad {
            strides[d] = 0;
        } else {
            let in_dim = in_shape[d - pad];
            let out_dim = out_shape[d];
            if in_dim == out_dim {
                strides[d] = running;
                running *= in_dim as u64;
            } else if in_dim == 1 {
                strides[d] = 0;
                running *= 1;
            } else {
                bail!("incompatible broadcast dims {in_shape:?} -> {out_shape:?}");
            }
        }
    }
    Ok(strides)
}

fn build_broadcast_binary_params(
    out_shape: &[usize],
    a_shape: &[usize],
    b_shape: &[usize],
    op: u32,
) -> Result<BroadcastBinaryParams> {
    let ndim = out_shape.len();
    ensure!(ndim >= 1 && ndim <= MAX_DIMS);
    let mut out_dims = [1u32; MAX_DIMS];
    let mut total = 1u64;
    for (d, &dim) in out_shape.iter().enumerate() {
        out_dims[d] = dim as u32;
        total *= dim as u64;
    }
    Ok(BroadcastBinaryParams {
        out_dims,
        a_strides: broadcast_strides(out_shape, a_shape)?,
        b_strides: broadcast_strides(out_shape, b_shape)?,
        ndim: ndim as u32,
        op,
        total,
    })
}

fn build_broadcast1_params(
    out_shape: &[usize],
    b_shape: &[usize],
) -> Result<(Broadcast1Params, usize)> {
    let ndim = out_shape.len();
    ensure!(ndim >= 1 && ndim <= MAX_DIMS);
    let cols = out_shape[ndim - 1];
    let mut out_dims = [1u32; MAX_DIMS];
    let mut total = 1u64;
    for (d, &dim) in out_shape.iter().enumerate() {
        out_dims[d] = dim as u32;
        total *= dim as u64;
    }
    let rows = total / cols as u64;
    Ok((
        Broadcast1Params {
            out_dims,
            a_strides: broadcast_strides(out_shape, out_shape)?,
            b_strides: broadcast_strides(out_shape, b_shape)?,
            ndim: ndim as u32,
            cols: cols as u32,
            rows,
        },
        cols,
    ))
}

fn launch_strided_copy(
    stream: &Arc<CudaStream>,
    copy_fn: &CudaFunction,
    copy_h2_fn: &CudaFunction,
    src: &CudaView<'_, half::f16>,
    dst: &mut CudaViewMut<'_, half::f16>,
    mut params: StridedCopyParams,
) -> Result<()> {
    if params.total == 0 {
        return Ok(());
    }
    let ndim = params.ndim as usize;
    let can_h2 = ndim >= 1
        && (params.dims[ndim - 1] & 1) == 0
        && params.src_strides[ndim - 1] == 1
        && params.dst_strides[ndim - 1] == 1
        && (params.src_offset & 1) == 0
        && (params.dst_offset & 1) == 0
        && params.src_strides[..ndim - 1].iter().all(|&s| s % 2 == 0)
        && params.dst_strides[..ndim - 1].iter().all(|&s| s % 2 == 0);

    if can_h2 {
        params.dims[ndim - 1] /= 2;
        params.src_offset /= 2;
        params.dst_offset /= 2;
        params.total /= 2;
        for d in 0..(ndim - 1) {
            params.src_strides[d] /= 2;
            params.dst_strides[d] /= 2;
        }
        let cfg = launch_1d(params.total);
        unsafe {
            stream
                .launch_builder(copy_h2_fn)
                .arg(src)
                .arg(dst)
                .arg(&params)
                .launch(cfg)?;
        }
    } else {
        let cfg = launch_1d(params.total);
        unsafe {
            stream
                .launch_builder(copy_fn)
                .arg(src)
                .arg(dst)
                .arg(&params)
                .launch(cfg)?;
        }
    }
    Ok(())
}
