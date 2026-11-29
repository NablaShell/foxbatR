use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, CudaView, CudaViewMut};
use serde::Deserialize;

pub const MAX_DIMS: usize = 8;
pub const EXPECTED_SCHEMA: &str = "birefnet-aot-plan/v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    Float16,
    Float32,
    Int64,
    Int32,
    Bool,
}

impl DType {
    pub const fn elem_bytes(self) -> usize {
        match self {
            DType::Float16 => 2,
            DType::Float32 | DType::Int32 => 4,
            DType::Int64 => 8,
            DType::Bool => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorShape {
    dims: [usize; MAX_DIMS],
    ndim: u8,
}

impl TensorShape {
    pub fn from_slice(dims: &[usize]) -> Result<Self> {
        ensure!(
            dims.len() <= MAX_DIMS,
            "tensor rank {} exceeds MAX_DIMS ({MAX_DIMS})",
            dims.len()
        );
        let mut arr = [0usize; MAX_DIMS];
        arr[..dims.len()].copy_from_slice(dims);
        Ok(Self {
            dims: arr,
            ndim: dims.len() as u8,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[usize] {
        &self.dims[..self.ndim as usize]
    }

    #[inline]
    pub fn ndim(&self) -> usize {
        self.ndim as usize
    }

    /// Number of elements; scalar `[]` has 1 element.
    #[inline]
    pub fn numel(&self) -> usize {
        self.as_slice().iter().product()
    }

    /// Contiguous row-major element strides for each dimension.
    pub fn contiguous_strides(&self) -> [usize; MAX_DIMS] {
        let mut strides = [0usize; MAX_DIMS];
        let n = self.ndim as usize;
        if n == 0 {
            return strides;
        }
        let mut s = 1usize;
        for d in (0..n).rev() {
            strides[d] = s;
            s *= self.dims[d];
        }
        strides
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorDesc {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WeightTensorMeta {
    pub offset: usize,
    pub nbytes: usize,
    pub dtype: DType,
    pub src_dtype: String,
    pub shape: Vec<usize>,
    #[serde(default)]
    pub alias_of: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WeightsPlan {
    pub file: String,
    pub alignment: usize,
    pub file_bytes: usize,
    pub fp16_bytes: usize,
    pub native_bytes: usize,
    pub unique_tensors: usize,
    pub total_tensors: usize,
    pub tensors: HashMap<String, WeightTensorMeta>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ArenaTensorMeta {
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub nbytes: usize,
    pub offset: usize,
    pub reserved: usize,
    pub first_node: isize,
    pub last_node: isize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ArenaPlan {
    pub alignment: usize,
    pub peak_bytes: usize,
    pub total_requested_bytes: usize,
    pub reuse_factor: f64,
    pub tensors: HashMap<String, ArenaTensorMeta>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InputKind {
    Weight,
    Constant,
    Input,
    Activation,
    None,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NodeInput {
    pub index: usize,
    pub name: Option<String>,
    pub kind: InputKind,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NodeOutput {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub nbytes: usize,
    pub arena_offset: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PlanNode {
    pub id: usize,
    pub op_type: String,
    pub name: String,
    #[serde(default)]
    pub domain: String,
    pub inputs: Vec<NodeInput>,
    pub outputs: Vec<NodeOutput>,
    #[serde(default)]
    pub attrs: serde_json::Value,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BatchPlan {
    pub batch_size: usize,
    pub projected: bool,
    pub projection_note: Option<String>,
    pub arena: ArenaPlan,
    pub input: TensorDesc,
    pub outputs: Vec<TensorDesc>,
    pub nodes: Vec<PlanNode>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GraphPlan {
    pub schema: String,
    pub source_model: String,
    pub input: TensorDesc,
    pub outputs: Vec<TensorDesc>,
    pub weights: WeightsPlan,
    pub plans: HashMap<String, BatchPlan>,
}

impl GraphPlan {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("failed to open graph plan {}", path.display()))?;
        let reader = BufReader::new(file);
        let plan: GraphPlan = serde_json::from_reader(reader)
            .with_context(|| format!("failed to parse graph plan {}", path.display()))?;
        ensure!(
            plan.schema == EXPECTED_SCHEMA,
            "unexpected graph plan schema `{}` (expected `{EXPECTED_SCHEMA}`)",
            plan.schema
        );
        Ok(plan)
    }

    pub fn batch_plan(&self, batch_size: usize) -> Result<&BatchPlan> {
        let key = batch_size.to_string();
        self.plans
            .get(&key)
            .with_context(|| format!("batch_size={batch_size} not found in graph_plan.json"))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferRegion {
    Arena,
    Weights,
}

#[derive(Debug, Clone, Copy)]
pub struct TensorSlot {
    pub region: BufferRegion,
    pub offset: usize,
    pub nbytes: usize,
    pub dtype: DType,
    pub shape: TensorShape,
}

/// Zero-allocation read-only tensor slice into either the static VRAM arena or weights buffer.
pub struct TensorView<'a> {
    bytes: CudaView<'a, u8>,
    shape: TensorShape,
    dtype: DType,
}

impl<'a> TensorView<'a> {
    #[inline]
    pub fn shape(&self) -> &[usize] {
        self.shape.as_slice()
    }

    #[inline]
    pub fn tensor_shape(&self) -> TensorShape {
        self.shape
    }

    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.ndim()
    }

    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    #[inline]
    pub fn nbytes(&self) -> usize {
        self.bytes.len()
    }

    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    #[inline]
    pub fn as_bytes(&self) -> &CudaView<'a, u8> {
        &self.bytes
    }

    pub fn as_f16(&self) -> Result<CudaView<'a, half::f16>> {
        ensure!(
            self.dtype == DType::Float16,
            "expected float16 tensor, got {:?}",
            self.dtype
        );
        let elems = self.numel();
        // SAFETY: arena tensors are 256B-aligned and weights are 128B-aligned (after repack),
        // both aligned for f16. Bounds are checked by `CudaView::transmute`.
        unsafe { self.bytes.transmute::<half::f16>(elems) }.with_context(|| {
            format!(
                "f16 view length mismatch: {} bytes < {} elements * 2",
                self.bytes.len(),
                elems
            )
        })
    }
}

/// Zero-allocation mutable tensor slice into the static VRAM arena.
pub struct TensorViewMut<'a> {
    bytes: CudaViewMut<'a, u8>,
    shape: TensorShape,
    dtype: DType,
}

impl<'a> TensorViewMut<'a> {
    #[inline]
    pub fn shape(&self) -> &[usize] {
        self.shape.as_slice()
    }

    #[inline]
    pub fn tensor_shape(&self) -> TensorShape {
        self.shape
    }

    #[inline]
    pub fn ndim(&self) -> usize {
        self.shape.ndim()
    }

    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    #[inline]
    pub fn nbytes(&self) -> usize {
        self.bytes.len()
    }

    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    #[inline]
    pub fn as_bytes(&self) -> CudaView<'_, u8> {
        self.bytes.as_view()
    }

    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut CudaViewMut<'a, u8> {
        &mut self.bytes
    }

    pub fn as_f16_mut(&mut self) -> Result<CudaViewMut<'_, half::f16>> {
        ensure!(
            self.dtype == DType::Float16,
            "expected float16 tensor, got {:?}",
            self.dtype
        );
        let elems = self.numel();
        let byte_len = self.bytes.len();
        // SAFETY: arena tensors are 256B-aligned and bounds are checked by `CudaViewMut::transmute_mut`.
        unsafe { self.bytes.transmute_mut::<half::f16>(elems) }.with_context(|| {
            format!("f16 mut view length mismatch: {byte_len} bytes < {elems} elements * 2")
        })
    }
}

/// Disjoint read-only view bank paired with an active mutable output slice in the arena.
/// Allows resolving arbitrary inputs (weights or non-overlapping arena activations) without
/// any heap allocations.
pub struct ReadSpace<'a> {
    slots: &'a [TensorSlot],
    name_to_id: &'a HashMap<String, TensorId>,
    weights: CudaView<'a, u8>,
    left: CudaViewMut<'a, u8>,
    right: CudaViewMut<'a, u8>,
    out_start: usize,
    out_end: usize,
}

impl<'a> ReadSpace<'a> {
    pub fn view_by_name(&self, name: &str) -> Result<TensorView<'_>> {
        let id = *self
            .name_to_id
            .get(name)
            .with_context(|| format!("unknown tensor `{name}`"))?;
        self.view(id)
    }

    pub fn view(&self, id: TensorId) -> Result<TensorView<'_>> {
        let slot = self
            .slots
            .get(id.0)
            .with_context(|| format!("invalid TensorId {}", id.0))?;
        let end = slot.offset + slot.nbytes;
        let bytes = match slot.region {
            BufferRegion::Weights => self.weights.slice(slot.offset..end),
            BufferRegion::Arena => {
                if end <= self.out_start {
                    self.left.slice(slot.offset..end)
                } else if slot.offset >= self.out_end {
                    let rel_start = slot.offset - self.out_end;
                    let rel_end = end - self.out_end;
                    self.right.slice(rel_start..rel_end)
                } else {
                    bail!(
                        "arena aliasing error: read range [{}..{}) overlaps output range [{}..{})",
                        slot.offset,
                        end,
                        self.out_start,
                        self.out_end
                    );
                }
            }
        };
        Ok(TensorView {
            bytes,
            shape: slot.shape,
            dtype: slot.dtype,
        })
    }
}

/// Single static VRAM arena + packed weights buffer for zero-allocation inference.
pub struct StaticArena {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    arena: CudaSlice<u8>,
    weights: CudaSlice<u8>,
    base_slots: Vec<TensorSlot>,
    slots: Vec<TensorSlot>,
    name_to_id: HashMap<String, TensorId>,
    const_i64: HashMap<TensorId, Vec<i64>>,
    const_f16_scalar: HashMap<TensorId, half::f16>,
    batch_size: usize,
    arena_peak_bytes: usize,
    weights_file_bytes: usize,
}

impl StaticArena {
    /// Load `graph_plan.json` and `weights_fp16.bin`, allocate the static VRAM arena
    /// and weights buffer in two single device allocations, and upload weights once.
    pub fn load(
        ctx: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        plan_path: impl AsRef<Path>,
        weights_path: impl AsRef<Path>,
        batch_size: usize,
    ) -> Result<Self> {
        let plan = GraphPlan::from_file(plan_path)?;
        Self::from_plan(ctx, stream, &plan, weights_path, batch_size)
    }

    /// Initialize the static VRAM arena and upload weights from an already-parsed [`GraphPlan`].
    pub fn from_plan(
        ctx: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        plan: &GraphPlan,
        weights_path: impl AsRef<Path>,
        batch_size: usize,
    ) -> Result<Self> {
        let batch_plan = plan.batch_plan(batch_size)?;
        ensure!(
            !batch_plan.projected,
            "batch_size={batch_size} is a projected plan and cannot be executed directly ({})",
            batch_plan
                .projection_note
                .as_deref()
                .unwrap_or("projected=true")
        );

        let weights_path = weights_path.as_ref();
        let weights_raw = std::fs::read(weights_path)
            .with_context(|| format!("failed to read weights file {}", weights_path.display()))?;
        ensure!(
            weights_raw.len() == plan.weights.file_bytes,
            "weights file size mismatch: got {} bytes, plan expects {} bytes",
            weights_raw.len(),
            plan.weights.file_bytes
        );

        let (base_slots, name_to_id) = build_slot_table(plan, batch_plan)?;
        let weights_aligned = normalize_weights_buffer(plan, &weights_raw)?;
        let (const_i64, const_f16_scalar) =
            extract_host_constants(plan, &name_to_id, &weights_aligned)?;

        // Single static allocation for the activation arena and single allocation for weights.
        let arena = stream
            .alloc_zeros::<u8>(batch_plan.arena.peak_bytes)
            .context("failed to allocate static VRAM activation arena")?;
        // SAFETY: every byte of `weights_dev` is immediately initialized by `memcpy_htod` below.
        let mut weights_dev = unsafe { stream.alloc::<u8>(weights_aligned.len()) }
            .context("failed to allocate VRAM weights buffer")?;
        stream
            .memcpy_htod(&weights_aligned, &mut weights_dev)
            .context("failed to upload weights_fp16.bin to VRAM")?;
        stream
            .synchronize()
            .context("failed to synchronize after weights upload")?;

        Ok(Self {
            ctx,
            stream,
            arena,
            weights: weights_dev,
            slots: base_slots.clone(),
            base_slots,
            name_to_id,
            const_i64,
            const_f16_scalar,
            batch_size,
            arena_peak_bytes: batch_plan.arena.peak_bytes,
            weights_file_bytes: plan.weights.file_bytes,
        })
    }

    /// Create an arena with zero-initialized weights (useful for synthetic unit tests).
    pub fn from_plan_with_zeroed_weights(
        ctx: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        plan: &GraphPlan,
        batch_size: usize,
    ) -> Result<Self> {
        let batch_plan = plan.batch_plan(batch_size)?;
        let (base_slots, name_to_id) = build_slot_table(plan, batch_plan)?;
        let arena = stream.alloc_zeros::<u8>(batch_plan.arena.peak_bytes)?;
        let weights = stream.alloc_zeros::<u8>(plan.weights.file_bytes)?;
        stream.synchronize()?;
        Ok(Self {
            ctx,
            stream,
            arena,
            weights,
            slots: base_slots.clone(),
            base_slots,
            name_to_id,
            const_i64: HashMap::new(),
            const_f16_scalar: HashMap::new(),
            batch_size,
            arena_peak_bytes: batch_plan.arena.peak_bytes,
            weights_file_bytes: plan.weights.file_bytes,
        })
    }

    #[inline]
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    #[inline]
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    #[inline]
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    #[inline]
    pub fn arena_peak_bytes(&self) -> usize {
        self.arena_peak_bytes
    }

    #[inline]
    pub fn weights_file_bytes(&self) -> usize {
        self.weights_file_bytes
    }

    #[inline]
    pub fn total_vram_bytes(&self) -> usize {
        self.arena_peak_bytes + self.weights_file_bytes
    }

    #[inline]
    pub fn num_tensors(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn tensor_id(&self, name: &str) -> Result<TensorId> {
        self.name_to_id
            .get(name)
            .copied()
            .with_context(|| format!("unknown tensor `{name}`"))
    }

    #[inline]
    pub fn slot(&self, id: TensorId) -> Result<&TensorSlot> {
        self.slots
            .get(id.0)
            .with_context(|| format!("invalid TensorId {}", id.0))
    }

    #[inline]
    pub fn base_slot(&self, id: TensorId) -> Result<&TensorSlot> {
        self.base_slots
            .get(id.0)
            .with_context(|| format!("invalid TensorId {}", id.0))
    }

    #[inline]
    pub fn const_i64(&self, id: TensorId) -> Result<&[i64]> {
        self.const_i64
            .get(&id)
            .map(Vec::as_slice)
            .with_context(|| format!("missing host int64 constant for TensorId {}", id.0))
    }

    #[inline]
    pub fn const_f16_scalar(&self, id: TensorId) -> Option<half::f16> {
        self.const_f16_scalar.get(&id).copied()
    }

    /// Reset all zero-copy aliases back to the static plan's original buffer slots.
    pub fn reset_aliases(&mut self) {
        self.slots.copy_from_slice(&self.base_slots);
    }

    /// Zero-copy metadata op (`Reshape`, `Unsqueeze`, `Squeeze`, `Identity`):
    /// points `dst` at `src`'s physical storage with `new_shape` without launching any kernel.
    pub fn alias_tensor(
        &mut self,
        dst: TensorId,
        src: TensorId,
        new_shape: TensorShape,
    ) -> Result<()> {
        let src_slot = *self.slot(src)?;
        let dst_base = *self.base_slot(dst)?;
        ensure!(
            src_slot.nbytes == dst_base.nbytes,
            "zero-copy alias byte size mismatch: src={} vs dst={}",
            src_slot.nbytes,
            dst_base.nbytes
        );
        self.slots[dst.0] = TensorSlot {
            region: src_slot.region,
            offset: src_slot.offset,
            nbytes: src_slot.nbytes,
            dtype: src_slot.dtype,
            shape: new_shape,
        };
        Ok(())
    }

    /// Driver-level D2D relocation (`cuMemcpyDtoDAsync`, no CUDA kernel) used only when
    /// a `Reshape`/`Unsqueeze` consumer would otherwise overwrite `src`'s physical region.
    pub fn relocate_copy(
        &mut self,
        dst: TensorId,
        src: TensorId,
        new_shape: TensorShape,
    ) -> Result<()> {
        let src_slot = *self.slot(src)?;
        let dst_base = *self.base_slot(dst)?;
        ensure!(
            dst_base.region == BufferRegion::Arena,
            "relocate_copy destination must be in arena"
        );
        ensure!(
            src_slot.nbytes == dst_base.nbytes,
            "relocate_copy byte size mismatch: src={} vs dst={}",
            src_slot.nbytes,
            dst_base.nbytes
        );

        let nbytes = src_slot.nbytes;
        if nbytes > 0 {
            match src_slot.region {
                BufferRegion::Weights => {
                    let src_view = self.weights.slice(src_slot.offset..src_slot.offset + nbytes);
                    let mut dst_view = self.arena.slice_mut(dst_base.offset..dst_base.offset + nbytes);
                    self.stream.memcpy_dtod(&src_view, &mut dst_view)?;
                }
                BufferRegion::Arena => {
                    if src_slot.offset != dst_base.offset {
                        let src_s = src_slot.offset;
                        let src_e = src_s + nbytes;
                        let dst_s = dst_base.offset;
                        let dst_e = dst_s + nbytes;
                        if src_e <= dst_s {
                            let (left, mut right) = self.arena.split_at_mut(dst_s);
                            let src_view = left.slice(src_s..src_e);
                            let mut dst_view = right.slice_mut(0..nbytes);
                            self.stream.memcpy_dtod(&src_view, &mut dst_view)?;
                        } else if dst_e <= src_s {
                            let (mut left, right) = self.arena.split_at_mut(src_s);
                            let src_view = right.slice(0..nbytes);
                            let mut dst_view = left.slice_mut(dst_s..dst_e);
                            self.stream.memcpy_dtod(&src_view, &mut dst_view)?;
                        } else {
                            bail!(
                                "relocate_copy overlap: src [{}..{}) vs dst [{}..{})",
                                src_s,
                                src_e,
                                dst_s,
                                dst_e
                            );
                        }
                    }
                }
            }
        }

        self.slots[dst.0] = TensorSlot {
            region: BufferRegion::Arena,
            offset: dst_base.offset,
            nbytes,
            dtype: dst_base.dtype,
            shape: new_shape,
        };
        Ok(())
    }

    pub fn resolve(&self, id: TensorId) -> Result<TensorView<'_>> {
        let slot = self.slot(id)?;
        let end = slot.offset + slot.nbytes;
        let bytes = match slot.region {
            BufferRegion::Arena => self.arena.slice(slot.offset..end),
            BufferRegion::Weights => self.weights.slice(slot.offset..end),
        };
        Ok(TensorView {
            bytes,
            shape: slot.shape,
            dtype: slot.dtype,
        })
    }

    pub fn resolve_by_name(&self, name: &str) -> Result<TensorView<'_>> {
        let id = self.tensor_id(name)?;
        self.resolve(id)
    }

    pub fn resolve_mut(&mut self, id: TensorId) -> Result<TensorViewMut<'_>> {
        let slot = *self.base_slot(id)?;
        ensure!(
            slot.region == BufferRegion::Arena,
            "cannot mutably resolve weights tensor (id={})",
            id.0
        );
        self.slots[id.0] = slot;
        let end = slot.offset + slot.nbytes;
        Ok(TensorViewMut {
            bytes: self.arena.slice_mut(slot.offset..end),
            shape: slot.shape,
            dtype: slot.dtype,
        })
    }

    pub fn resolve_mut_by_name(&mut self, name: &str) -> Result<TensorViewMut<'_>> {
        let id = self.tensor_id(name)?;
        self.resolve_mut(id)
    }

    /// Split the arena around output `out_id` and pass a zero-allocation `ReadSpace`
    /// (for weights and non-overlapping arena inputs) plus a mutable `TensorViewMut` for `out_id`
    /// into `f`.
    pub fn with_output<R>(
        &mut self,
        out_id: TensorId,
        f: impl FnOnce(&ReadSpace<'_>, &mut TensorViewMut<'_>) -> Result<R>,
    ) -> Result<R> {
        let out_slot = *self.base_slot(out_id)?;
        ensure!(
            out_slot.region == BufferRegion::Arena,
            "output tensor (id={}) must reside in activation arena",
            out_id.0
        );
        // Ensure `out_id` resolves to its planned arena location after this write.
        self.slots[out_id.0] = out_slot;

        let out_start = out_slot.offset;
        let out_len = out_slot.nbytes;
        let out_end = out_start + out_len;

        let (left, mut rest) = self.arena.split_at_mut(out_start);
        let (out_bytes, right) = rest.split_at_mut(out_len);

        let reads = ReadSpace {
            slots: &self.slots,
            name_to_id: &self.name_to_id,
            weights: self.weights.as_view(),
            left,
            right,
            out_start,
            out_end,
        };
        let mut out = TensorViewMut {
            bytes: out_bytes,
            shape: out_slot.shape,
            dtype: out_slot.dtype,
        };
        f(&reads, &mut out)
    }

    pub fn with_output_name<R>(
        &mut self,
        out_name: &str,
        f: impl FnOnce(&ReadSpace<'_>, &mut TensorViewMut<'_>) -> Result<R>,
    ) -> Result<R> {
        let out_id = self.tensor_id(out_name)?;
        self.with_output(out_id, f)
    }

    /// Variant of [`StaticArena::with_output`] for kernels that support exact in-place execution
    /// (`src_id` and `out_id` share the exact same arena byte range `[offset..offset+nbytes)`).
    /// Passes `is_inplace = true` when `src_id` and `out_id` share the same physical range.
    pub fn with_maybe_inplace_output<R>(
        &mut self,
        out_id: TensorId,
        src_id: TensorId,
        f: impl FnOnce(&ReadSpace<'_>, bool, &mut TensorViewMut<'_>) -> Result<R>,
    ) -> Result<R> {
        let out_slot = *self.base_slot(out_id)?;
        let src_slot = *self.slot(src_id)?;
        ensure!(
            out_slot.region == BufferRegion::Arena,
            "output tensor (id={}) must reside in activation arena",
            out_id.0
        );
        let is_inplace = src_slot.region == BufferRegion::Arena
            && src_slot.offset == out_slot.offset
            && src_slot.nbytes == out_slot.nbytes;

        self.slots[out_id.0] = out_slot;

        let out_start = out_slot.offset;
        let out_len = out_slot.nbytes;
        let out_end = out_start + out_len;

        let (left, mut rest) = self.arena.split_at_mut(out_start);
        let (out_bytes, right) = rest.split_at_mut(out_len);

        let reads = ReadSpace {
            slots: &self.slots,
            name_to_id: &self.name_to_id,
            weights: self.weights.as_view(),
            left,
            right,
            out_start,
            out_end,
        };
        let mut out = TensorViewMut {
            bytes: out_bytes,
            shape: out_slot.shape,
            dtype: out_slot.dtype,
        };
        f(&reads, is_inplace, &mut out)
    }

    pub fn upload_f16(&mut self, name: &str, data: &[half::f16]) -> Result<()> {
        let stream = self.stream.clone();
        let mut view = self.resolve_mut_by_name(name)?;
        ensure!(
            data.len() == view.numel(),
            "upload_f16 length mismatch for `{name}`: got {}, expected {}",
            data.len(),
            view.numel()
        );
        let mut f16_view = view.as_f16_mut()?;
        stream.memcpy_htod(data, &mut f16_view)?;
        Ok(())
    }

    pub fn download_f16(&self, name: &str) -> Result<Vec<half::f16>> {
        let id = self.tensor_id(name)?;
        self.download_f16_by_id(id)
    }

    pub fn download_f16_by_id(&self, id: TensorId) -> Result<Vec<half::f16>> {
        let view = self.resolve(id)?;
        let f16_view = view.as_f16()?;
        let out = self.stream.clone_dtoh(&f16_view)?;
        Ok(out)
    }
}

#[inline]
const fn align_up(val: usize, align: usize) -> usize {
    if align == 0 {
        val
    } else {
        (val + align - 1) / align * align
    }
}

/// Normalize `weights_fp16.bin` to guarantee every weight tensor lies at its exact `meta.offset`
/// (128-byte aligned). Handles both clean files and files generated with the double-padding bug
/// in `inspect_birefnet.py::pack_weights` (`pos` not updated after trailing alignment padding).
fn normalize_weights_buffer(plan: &GraphPlan, raw: &[u8]) -> Result<Vec<u8>> {
    let align = plan.weights.alignment;
    let mut uniques: Vec<(&str, &WeightTensorMeta)> = plan
        .weights
        .tensors
        .iter()
        .filter(|(_, m)| m.alias_of.is_none())
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    uniques.sort_by(|a, b| a.1.offset.cmp(&b.1.offset).then_with(|| a.0.cmp(b.0)));

    if uniques.is_empty() {
        return Ok(raw.to_vec());
    }

    let last = uniques.last().unwrap().1;
    let logical_end = align_up(last.offset + last.nbytes, align);

    if raw.len() == logical_end {
        return Ok(raw.to_vec());
    }

    // Recompute physical offsets under the trailing-padding drift layout.
    let mut pos = 0usize;
    let mut actual_pos = 0usize;
    let mut ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(uniques.len());
    for (name, meta) in &uniques {
        let off = align_up(pos, align);
        ensure!(
            off == meta.offset,
            "weight layout mismatch at `{name}`: expected offset {off}, got {}",
            meta.offset
        );
        if off > pos {
            actual_pos += off - pos;
        }
        ranges.push((actual_pos, meta.offset, meta.nbytes));
        actual_pos += meta.nbytes;
        pos = off + meta.nbytes;
        if align > 0 && pos % align != 0 {
            actual_pos += align - (pos % align);
        }
    }

    ensure!(
        raw.len() == actual_pos,
        "weights file length {} matches neither logical_end ({logical_end}) nor drifted end ({actual_pos})",
        raw.len()
    );

    let mut aligned = vec![0u8; logical_end];
    for (src_off, dst_off, nbytes) in ranges {
        aligned[dst_off..dst_off + nbytes].copy_from_slice(&raw[src_off..src_off + nbytes]);
    }
    Ok(aligned)
}

fn extract_host_constants(
    plan: &GraphPlan,
    name_to_id: &HashMap<String, TensorId>,
    weights_aligned: &[u8],
) -> Result<(HashMap<TensorId, Vec<i64>>, HashMap<TensorId, half::f16>)> {
    let mut const_i64 = HashMap::new();
    let mut const_f16_scalar = HashMap::new();

    for (name, meta) in &plan.weights.tensors {
        let id = name_to_id[name];
        let slice = &weights_aligned[meta.offset..meta.offset + meta.nbytes];
        match meta.dtype {
            DType::Int64 => {
                ensure!(slice.len() % 8 == 0, "int64 constant `{name}` unaligned size");
                let vals: Vec<i64> = slice
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                const_i64.insert(id, vals);
            }
            DType::Float16 if meta.nbytes == 2 => {
                let bits = u16::from_le_bytes([slice[0], slice[1]]);
                const_f16_scalar.insert(id, half::f16::from_bits(bits));
            }
            _ => {}
        }
    }

    Ok((const_i64, const_f16_scalar))
}

fn build_slot_table(
    plan: &GraphPlan,
    batch_plan: &BatchPlan,
) -> Result<(Vec<TensorSlot>, HashMap<String, TensorId>)> {
    let total = plan.weights.tensors.len() + batch_plan.arena.tensors.len();
    let mut slots = Vec::with_capacity(total);
    let mut name_to_id = HashMap::with_capacity(total);

    for (name, meta) in &plan.weights.tensors {
        let shape = TensorShape::from_slice(&meta.shape)
            .with_context(|| format!("invalid weight shape for `{name}`"))?;
        let expected_bytes = shape.numel() * meta.dtype.elem_bytes();
        ensure!(
            meta.nbytes == expected_bytes,
            "weight `{name}` nbytes mismatch: plan={}, expected={expected_bytes}",
            meta.nbytes
        );
        ensure!(
            meta.offset + meta.nbytes <= plan.weights.file_bytes,
            "weight `{name}` exceeds weights file bounds ({} + {} > {})",
            meta.offset,
            meta.nbytes,
            plan.weights.file_bytes
        );
        if plan.weights.alignment > 0 {
            ensure!(
                meta.offset % plan.weights.alignment == 0,
                "weight `{name}` offset {} not aligned to {}",
                meta.offset,
                plan.weights.alignment
            );
        }

        let id = TensorId(slots.len());
        slots.push(TensorSlot {
            region: BufferRegion::Weights,
            offset: meta.offset,
            nbytes: meta.nbytes,
            dtype: meta.dtype,
            shape,
        });
        ensure!(
            name_to_id.insert(name.clone(), id).is_none(),
            "duplicate tensor name `{name}`"
        );
    }

    for (name, meta) in &batch_plan.arena.tensors {
        let shape = TensorShape::from_slice(&meta.shape)
            .with_context(|| format!("invalid activation shape for `{name}`"))?;
        let expected_bytes = shape.numel() * meta.dtype.elem_bytes();
        ensure!(
            meta.nbytes == expected_bytes,
            "activation `{name}` nbytes mismatch: plan={}, expected={expected_bytes}",
            meta.nbytes
        );
        ensure!(
            meta.offset + meta.nbytes <= batch_plan.arena.peak_bytes,
            "activation `{name}` exceeds arena peak_bytes ({} + {} > {})",
            meta.offset,
            meta.nbytes,
            batch_plan.arena.peak_bytes
        );
        if batch_plan.arena.alignment > 0 && meta.nbytes > 0 {
            ensure!(
                meta.offset % batch_plan.arena.alignment == 0,
                "activation `{name}` offset {} not aligned to {}",
                meta.offset,
                batch_plan.arena.alignment
            );
        }

        let id = TensorId(slots.len());
        slots.push(TensorSlot {
            region: BufferRegion::Arena,
            offset: meta.offset,
            nbytes: meta.nbytes,
            dtype: meta.dtype,
            shape,
        });
        ensure!(
            name_to_id.insert(name.clone(), id).is_none(),
            "duplicate tensor name `{name}` (collides between weights and arena)"
        );
    }

    Ok((slots, name_to_id))
}
