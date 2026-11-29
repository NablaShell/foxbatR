use std::collections::HashMap;
use std::ffi::{c_int, c_longlong, c_void};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{bail, ensure, Result};
use cudarc::cublas::{result, sys, CudaBlas};
use cudarc::driver::{CudaStream, CudaView, CudaViewMut, DevicePtr, DevicePtrMut};

use crate::arena::{TensorView, TensorViewMut};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GemmAlgoKey {
    pub batched: bool,
    pub trans_a: bool,
    pub trans_b: bool,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub batch_count: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct AutotuneGemmJob {
    pub batched: bool,
    pub cfg: RowMajorGemmConfig,
    pub batch_count: usize,
    pub stride_a: usize,
    pub stride_b: usize,
    pub stride_c: usize,
}

/// Compute precision for cuBLAS FP16 (`CUDA_R_16F`) matrix multiplications.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ComputePrecision {
    /// `CUBLAS_COMPUTE_32F` — FP16 storage (`CUDA_R_16F`), FP32 accumulation.
    /// Recommended on Turing `sm_75` without Tensor Cores for large-K reductions.
    #[default]
    F32Accum,
    /// `CUBLAS_COMPUTE_16F` — FP16 storage (`CUDA_R_16F`), FP16 accumulation.
    F16Accum,
}

impl ComputePrecision {
    const fn to_cublas(self) -> sys::cublasComputeType_t {
        match self {
            ComputePrecision::F32Accum => sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            ComputePrecision::F16Accum => sys::cublasComputeType_t::CUBLAS_COMPUTE_16F,
        }
    }
}

/// Row-major GEMM configuration: `C[M, N] = alpha * opA(A) * opB(B) + beta * C[M, N]`.
#[derive(Debug, Clone, Copy)]
pub struct RowMajorGemmConfig {
    pub trans_a: bool,
    pub trans_b: bool,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lda: usize,
    pub ldb: usize,
    pub ldc: usize,
    pub alpha: f32,
    pub beta: f32,
}

/// Row-major strided batched GEMM configuration:
/// `C[b] = alpha * opA(A[b]) * opB(B[b]) + beta * C[b]` for `b in 0..batch_count`.
#[derive(Debug, Clone, Copy)]
pub struct RowMajorBatchedGemmConfig {
    pub gemm: RowMajorGemmConfig,
    pub batch_count: usize,
    pub stride_a: usize,
    pub stride_b: usize,
    pub stride_c: usize,
}

/// Wrapper over `cudarc::cublas::CudaBlas` configured for FP16 (`CUDA_R_16F`)
/// with `CUBLAS_DEFAULT_MATH` (SIMT path for `sm_75` without Tensor Cores).
pub struct CublasOps {
    blas: CudaBlas,
    stream: Arc<CudaStream>,
    precision: ComputePrecision,
    algo_cache: Mutex<HashMap<GemmAlgoKey, sys::cublasGemmAlgo_t>>,
}

impl CublasOps {
    pub fn new(stream: Arc<CudaStream>) -> Result<Self> {
        Self::with_precision(stream, ComputePrecision::default())
    }

    pub fn with_precision(stream: Arc<CudaStream>, precision: ComputePrecision) -> Result<Self> {
        let blas = CudaBlas::new(stream.clone())?;
        // Ensure standard CUDA-core math mode (no Tensor Core math).
        unsafe {
            sys::cublasSetMathMode(*blas.handle(), sys::cublasMath_t::CUBLAS_DEFAULT_MATH)
                .result()?;
        }
        Ok(Self {
            blas,
            stream,
            precision,
            algo_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Probe `cublasGemmAlgo_t` (-1..=23) once per unique large GEMM shape during init.
    pub fn autotune_shapes(&self, jobs: &[AutotuneGemmJob]) -> Result<()> {
        let mut unique: HashMap<GemmAlgoKey, AutotuneGemmJob> = HashMap::new();
        for &job in jobs {
            let flops = job
                .batch_count
                .saturating_mul(job.cfg.m)
                .saturating_mul(job.cfg.n)
                .saturating_mul(job.cfg.k);
            if flops < 1_000_000 {
                continue;
            }
            let key = GemmAlgoKey {
                batched: job.batched,
                trans_a: job.cfg.trans_a,
                trans_b: job.cfg.trans_b,
                m: job.cfg.m,
                n: job.cfg.n,
                k: job.cfg.k,
                batch_count: if job.batched { job.batch_count } else { 1 },
            };
            unique.entry(key).or_insert(job);
        }
        if unique.is_empty() {
            return Ok(());
        }

        let mut max_a = 1usize;
        let mut max_b = 1usize;
        let mut max_c = 1usize;
        for job in unique.values() {
            let c = &job.cfg;
            let a_rows = if c.trans_a { c.k } else { c.m };
            let b_rows = if c.trans_b { c.n } else { c.k };
            let need_a = a_rows * c.lda + (job.batch_count.saturating_sub(1)) * job.stride_a;
            let need_b = b_rows * c.ldb + (job.batch_count.saturating_sub(1)) * job.stride_b;
            let need_c = c.m * c.ldc + (job.batch_count.saturating_sub(1)) * job.stride_c;
            max_a = max_a.max(need_a);
            max_b = max_b.max(need_b);
            max_c = max_c.max(need_c);
        }

        let a_buf = self.stream.alloc_zeros::<half::f16>(max_a)?;
        let b_buf = self.stream.alloc_zeros::<half::f16>(max_b)?;
        let mut c_buf = self.stream.alloc_zeros::<half::f16>(max_c)?;

        let alpha_f32 = 1.0f32;
        let beta_f32 = 0.0f32;
        let alpha_f16 = half::f16::from_f32(1.0);
        let beta_f16 = half::f16::from_f32(0.0);
        let (alpha_ptr, beta_ptr) =
            scalar_ptrs(self.precision, &alpha_f32, &beta_f32, &alpha_f16, &beta_f16);

        let (a_ptr, _ra) = a_buf.device_ptr(&self.stream);
        let (b_ptr, _rb) = b_buf.device_ptr(&self.stream);
        let (c_ptr, _rc) = c_buf.device_ptr_mut(&self.stream);

        let mut tuned = self.algo_cache.lock().unwrap();
        for (key, job) in unique {
            if tuned.contains_key(&key) {
                continue;
            }
            let c = job.cfg;
            let transa_cm = cublas_op(c.trans_b);
            let transb_cm = cublas_op(c.trans_a);
            let m_cm = to_c_int(c.n, "n")?;
            let n_cm = to_c_int(c.m, "m")?;
            let k_cm = to_c_int(c.k, "k")?;
            let lda_cm = to_c_int(c.ldb, "ldb")?;
            let ldb_cm = to_c_int(c.lda, "lda")?;
            let ldc_cm = to_c_int(c.ldc, "ldc")?;
            let batch_cm = to_c_int(job.batch_count, "batch_count")?;
            let stride_a_cm = to_c_longlong(job.stride_b, "stride_b")?;
            let stride_b_cm = to_c_longlong(job.stride_a, "stride_a")?;
            let stride_c_cm = to_c_longlong(job.stride_c, "stride_c")?;

            let mut best_algo = sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT;
            let mut best_ns = u128::MAX;

            for algo_id in -1i32..=23 {
                let algo: sys::cublasGemmAlgo_t = unsafe { std::mem::transmute(algo_id) };
                let ok = unsafe {
                    if job.batched {
                        result::gemm_strided_batched_ex(
                            *self.blas.handle(),
                            transa_cm,
                            transb_cm,
                            m_cm,
                            n_cm,
                            k_cm,
                            alpha_ptr,
                            b_ptr as *const c_void,
                            sys::cudaDataType_t::CUDA_R_16F,
                            lda_cm,
                            stride_a_cm,
                            a_ptr as *const c_void,
                            sys::cudaDataType_t::CUDA_R_16F,
                            ldb_cm,
                            stride_b_cm,
                            beta_ptr,
                            c_ptr as *mut c_void,
                            sys::cudaDataType_t::CUDA_R_16F,
                            ldc_cm,
                            stride_c_cm,
                            batch_cm,
                            self.precision.to_cublas(),
                            algo,
                        )
                    } else {
                        result::gemm_ex(
                            *self.blas.handle(),
                            transa_cm,
                            transb_cm,
                            m_cm,
                            n_cm,
                            k_cm,
                            alpha_ptr,
                            b_ptr as *const c_void,
                            sys::cudaDataType_t::CUDA_R_16F,
                            lda_cm,
                            a_ptr as *const c_void,
                            sys::cudaDataType_t::CUDA_R_16F,
                            ldb_cm,
                            beta_ptr,
                            c_ptr as *mut c_void,
                            sys::cudaDataType_t::CUDA_R_16F,
                            ldc_cm,
                            self.precision.to_cublas(),
                            algo,
                        )
                    }
                };
                if ok.is_err() {
                    continue;
                }
                self.stream.synchronize()?;
                let t0 = Instant::now();
                for _ in 0..3 {
                    unsafe {
                        if job.batched {
                            result::gemm_strided_batched_ex(
                                *self.blas.handle(),
                                transa_cm,
                                transb_cm,
                                m_cm,
                                n_cm,
                                k_cm,
                                alpha_ptr,
                                b_ptr as *const c_void,
                                sys::cudaDataType_t::CUDA_R_16F,
                                lda_cm,
                                stride_a_cm,
                                a_ptr as *const c_void,
                                sys::cudaDataType_t::CUDA_R_16F,
                                ldb_cm,
                                stride_b_cm,
                                beta_ptr,
                                c_ptr as *mut c_void,
                                sys::cudaDataType_t::CUDA_R_16F,
                                ldc_cm,
                                stride_c_cm,
                                batch_cm,
                                self.precision.to_cublas(),
                                algo,
                            )?;
                        } else {
                            result::gemm_ex(
                                *self.blas.handle(),
                                transa_cm,
                                transb_cm,
                                m_cm,
                                n_cm,
                                k_cm,
                                alpha_ptr,
                                b_ptr as *const c_void,
                                sys::cudaDataType_t::CUDA_R_16F,
                                lda_cm,
                                a_ptr as *const c_void,
                                sys::cudaDataType_t::CUDA_R_16F,
                                ldb_cm,
                                beta_ptr,
                                c_ptr as *mut c_void,
                                sys::cudaDataType_t::CUDA_R_16F,
                                ldc_cm,
                                self.precision.to_cublas(),
                                algo,
                            )?;
                        }
                    }
                }
                self.stream.synchronize()?;
                let ns = t0.elapsed().as_nanos();
                if ns < best_ns {
                    best_ns = ns;
                    best_algo = algo;
                }
            }
            tuned.insert(key, best_algo);
        }
        Ok(())
    }

    pub fn math_mode(&self) -> Result<sys::cublasMath_t> {
        let mut mode = std::mem::MaybeUninit::uninit();
        unsafe {
            sys::cublasGetMathMode(*self.blas.handle(), mode.as_mut_ptr()).result()?;
            Ok(mode.assume_init())
        }
    }

    #[inline]
    pub fn precision(&self) -> ComputePrecision {
        self.precision
    }

    #[inline]
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Execute row-major FP16 `cublasGemmEx` (`CUDA_R_16F`, `CUBLAS_DEFAULT_MATH`).
    ///
    /// Uses `C^T = opB(B)^T * opA(A)^T` to compute row-major `C = alpha * opA(A) * opB(B) + beta * C`
    /// directly without transposing buffers.
    pub fn gemm_ex(
        &self,
        cfg: RowMajorGemmConfig,
        a: &CudaView<'_, half::f16>,
        b: &CudaView<'_, half::f16>,
        c: &mut CudaViewMut<'_, half::f16>,
    ) -> Result<()> {
        validate_gemm_dims(&cfg, a.len(), b.len(), c.len())?;

        let transa_cm = cublas_op(cfg.trans_b);
        let transb_cm = cublas_op(cfg.trans_a);
        let m_cm = to_c_int(cfg.n, "n")?;
        let n_cm = to_c_int(cfg.m, "m")?;
        let k_cm = to_c_int(cfg.k, "k")?;
        let lda_cm = to_c_int(cfg.ldb, "ldb")?;
        let ldb_cm = to_c_int(cfg.lda, "lda")?;
        let ldc_cm = to_c_int(cfg.ldc, "ldc")?;

        let alpha_f32 = cfg.alpha;
        let beta_f32 = cfg.beta;
        let alpha_f16 = half::f16::from_f32(cfg.alpha);
        let beta_f16 = half::f16::from_f32(cfg.beta);
        let (alpha_ptr, beta_ptr) = scalar_ptrs(self.precision, &alpha_f32, &beta_f32, &alpha_f16, &beta_f16);

        let (a_ptr, _rec_a) = a.device_ptr(&self.stream);
        let (b_ptr, _rec_b) = b.device_ptr(&self.stream);
        let (c_ptr, _rec_c) = c.device_ptr_mut(&self.stream);

        let algo = {
            let key = GemmAlgoKey {
                batched: false,
                trans_a: cfg.trans_a,
                trans_b: cfg.trans_b,
                m: cfg.m,
                n: cfg.n,
                k: cfg.k,
                batch_count: 1,
            };
            self.algo_cache
                .lock()
                .unwrap()
                .get(&key)
                .copied()
                .unwrap_or(sys::cublasGemmAlgo_t::CUBLAS_GEMM_ALGO3)
        };

        // SAFETY: dimensions and slice bounds were verified above, pointers belong to valid
        // `CudaView`/`CudaViewMut` on the same stream, and scalar pointer types match `compute_type`.
        unsafe {
            let res = result::gemm_ex(
                *self.blas.handle(),
                transa_cm,
                transb_cm,
                m_cm,
                n_cm,
                k_cm,
                alpha_ptr,
                b_ptr as *const c_void,
                sys::cudaDataType_t::CUDA_R_16F,
                lda_cm,
                a_ptr as *const c_void,
                sys::cudaDataType_t::CUDA_R_16F,
                ldb_cm,
                beta_ptr,
                c_ptr as *mut c_void,
                sys::cudaDataType_t::CUDA_R_16F,
                ldc_cm,
                self.precision.to_cublas(),
                algo,
            );
            if res.is_err() {
                result::gemm_ex(
                    *self.blas.handle(),
                    transa_cm,
                    transb_cm,
                    m_cm,
                    n_cm,
                    k_cm,
                    alpha_ptr,
                    b_ptr as *const c_void,
                    sys::cudaDataType_t::CUDA_R_16F,
                    lda_cm,
                    a_ptr as *const c_void,
                    sys::cudaDataType_t::CUDA_R_16F,
                    ldb_cm,
                    beta_ptr,
                    c_ptr as *mut c_void,
                    sys::cudaDataType_t::CUDA_R_16F,
                    ldc_cm,
                    self.precision.to_cublas(),
                    sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )?;
            }
        }
        Ok(())
    }

    /// Execute row-major FP16 `cublasGemmStridedBatchedEx` (`CUDA_R_16F`, `CUBLAS_DEFAULT_MATH`).
    pub fn gemm_strided_batched_ex(
        &self,
        cfg: RowMajorBatchedGemmConfig,
        a: &CudaView<'_, half::f16>,
        b: &CudaView<'_, half::f16>,
        c: &mut CudaViewMut<'_, half::f16>,
    ) -> Result<()> {
        ensure!(cfg.batch_count >= 1, "batch_count must be >= 1");
        validate_batched_gemm_dims(&cfg, a.len(), b.len(), c.len())?;

        let transa_cm = cublas_op(cfg.gemm.trans_b);
        let transb_cm = cublas_op(cfg.gemm.trans_a);
        let m_cm = to_c_int(cfg.gemm.n, "n")?;
        let n_cm = to_c_int(cfg.gemm.m, "m")?;
        let k_cm = to_c_int(cfg.gemm.k, "k")?;
        let lda_cm = to_c_int(cfg.gemm.ldb, "ldb")?;
        let ldb_cm = to_c_int(cfg.gemm.lda, "lda")?;
        let ldc_cm = to_c_int(cfg.gemm.ldc, "ldc")?;
        let batch_cm = to_c_int(cfg.batch_count, "batch_count")?;
        let stride_a_cm = to_c_longlong(cfg.stride_b, "stride_b")?;
        let stride_b_cm = to_c_longlong(cfg.stride_a, "stride_a")?;
        let stride_c_cm = to_c_longlong(cfg.stride_c, "stride_c")?;

        let alpha_f32 = cfg.gemm.alpha;
        let beta_f32 = cfg.gemm.beta;
        let alpha_f16 = half::f16::from_f32(cfg.gemm.alpha);
        let beta_f16 = half::f16::from_f32(cfg.gemm.beta);
        let (alpha_ptr, beta_ptr) = scalar_ptrs(self.precision, &alpha_f32, &beta_f32, &alpha_f16, &beta_f16);

        let (a_ptr, _rec_a) = a.device_ptr(&self.stream);
        let (b_ptr, _rec_b) = b.device_ptr(&self.stream);
        let (c_ptr, _rec_c) = c.device_ptr_mut(&self.stream);

        let algo = {
            let key = GemmAlgoKey {
                batched: true,
                trans_a: cfg.gemm.trans_a,
                trans_b: cfg.gemm.trans_b,
                m: cfg.gemm.m,
                n: cfg.gemm.n,
                k: cfg.gemm.k,
                batch_count: cfg.batch_count,
            };
            self.algo_cache
                .lock()
                .unwrap()
                .get(&key)
                .copied()
                .unwrap_or(sys::cublasGemmAlgo_t::CUBLAS_GEMM_ALGO3)
        };

        // SAFETY: dimensions, strides, and slice bounds were verified above.
        unsafe {
            let res = result::gemm_strided_batched_ex(
                *self.blas.handle(),
                transa_cm,
                transb_cm,
                m_cm,
                n_cm,
                k_cm,
                alpha_ptr,
                b_ptr as *const c_void,
                sys::cudaDataType_t::CUDA_R_16F,
                lda_cm,
                stride_a_cm,
                a_ptr as *const c_void,
                sys::cudaDataType_t::CUDA_R_16F,
                ldb_cm,
                stride_b_cm,
                beta_ptr,
                c_ptr as *mut c_void,
                sys::cudaDataType_t::CUDA_R_16F,
                ldc_cm,
                stride_c_cm,
                batch_cm,
                self.precision.to_cublas(),
                algo,
            );
            if res.is_err() {
                result::gemm_strided_batched_ex(
                    *self.blas.handle(),
                    transa_cm,
                    transb_cm,
                    m_cm,
                    n_cm,
                    k_cm,
                    alpha_ptr,
                    b_ptr as *const c_void,
                    sys::cudaDataType_t::CUDA_R_16F,
                    lda_cm,
                    stride_a_cm,
                    a_ptr as *const c_void,
                    sys::cudaDataType_t::CUDA_R_16F,
                    ldb_cm,
                    stride_b_cm,
                    beta_ptr,
                    c_ptr as *mut c_void,
                    sys::cudaDataType_t::CUDA_R_16F,
                    ldc_cm,
                    stride_c_cm,
                    batch_cm,
                    self.precision.to_cublas(),
                    sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )?;
            }
        }
        Ok(())
    }

    /// ONNX `MatMul` over FP16 `TensorView`s:
    /// - 2D x 2D: `[M, K] @ [K, N] -> [M, N]`
    /// - ND x 2D: `[..., M, K] @ [K, N] -> [..., M, N]` (flattened into 1 GEMM)
    /// - 2D x ND: `[M, K] @ [B..., K, N] -> [B..., M, N]` (`stride_a = 0` batched GEMM)
    /// - ND x ND: `[B..., M, K] @ [B..., K, N] -> [B..., M, N]` (batched GEMM)
    pub fn matmul(
        &self,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
        out: &mut TensorViewMut<'_>,
    ) -> Result<()> {
        let a_shape = a.tensor_shape();
        let b_shape = b.tensor_shape();
        let out_shape = out.tensor_shape();
        let a_shape = a_shape.as_slice();
        let b_shape = b_shape.as_slice();
        let out_shape = out_shape.as_slice();

        ensure!(
            a_shape.len() >= 2 && b_shape.len() >= 2,
            "MatMul requires rank >= 2, got {:?} @ {:?}",
            a_shape,
            b_shape
        );

        let a_f16 = a.as_f16()?;
        let b_f16 = b.as_f16()?;
        let mut out_f16 = out.as_f16_mut()?;

        let m = a_shape[a_shape.len() - 2];
        let k_a = a_shape[a_shape.len() - 1];
        let k_b = b_shape[b_shape.len() - 2];
        let n = b_shape[b_shape.len() - 1];
        ensure!(
            k_a == k_b,
            "MatMul inner dim mismatch: {:?} @ {:?}",
            a_shape,
            b_shape
        );
        let k = k_a;

        let a_batch = &a_shape[..a_shape.len() - 2];
        let b_batch = &b_shape[..b_shape.len() - 2];

        // Case 1: B is 2D (`[M, K] @ [K, N]` or `[B..., M, K] @ [K, N]`) -> single 2D GEMM.
        if b_batch.is_empty() {
            let batch_a: usize = a_batch.iter().product();
            let m_flat = batch_a * m;
            ensure!(
                out_shape.len() == a_shape.len()
                    && &out_shape[..a_batch.len()] == a_batch
                    && out_shape[out_shape.len() - 2..] == [m, n],
                "MatMul output shape mismatch: expected [..{m}, {n}], got {:?}",
                out_shape
            );
            return self.gemm_ex(
                RowMajorGemmConfig {
                    trans_a: false,
                    trans_b: false,
                    m: m_flat,
                    n,
                    k,
                    lda: k,
                    ldb: n,
                    ldc: n,
                    alpha: 1.0,
                    beta: 0.0,
                },
                &a_f16,
                &b_f16,
                &mut out_f16,
            );
        }

        // Case 2: A is 2D and B is ND (`[M, K] @ [B..., K, N]`)
        if a_batch.is_empty() {
            let batch_b: usize = b_batch.iter().product();
            ensure!(
                out_shape.len() == b_shape.len()
                    && &out_shape[..b_batch.len()] == b_batch
                    && out_shape[out_shape.len() - 2..] == [m, n],
                "MatMul output shape mismatch: expected [..{m}, {n}], got {:?}",
                out_shape
            );
            if batch_b == 1 {
                return self.gemm_ex(
                    RowMajorGemmConfig {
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
                    &a_f16,
                    &b_f16,
                    &mut out_f16,
                );
            }
            return self.gemm_strided_batched_ex(
                RowMajorBatchedGemmConfig {
                    gemm: RowMajorGemmConfig {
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
                    batch_count: batch_b,
                    stride_a: 0,
                    stride_b: k * n,
                    stride_c: m * n,
                },
                &a_f16,
                &b_f16,
                &mut out_f16,
            );
        }

        // Case 3: Both A and B have batch dims. Require matching batch dims (or trivial 1s).
        ensure!(
            a_batch == b_batch,
            "MatMul mismatched batch dims not supported without broadcast kernel: {:?} @ {:?}",
            a_shape,
            b_shape
        );
        ensure!(
            out_shape.len() == a_shape.len()
                && &out_shape[..a_batch.len()] == a_batch
                && out_shape[out_shape.len() - 2..] == [m, n],
            "MatMul output shape mismatch: {:?} @ {:?} -> {:?}",
            a_shape,
            b_shape,
            out_shape
        );

        let batch_count: usize = a_batch.iter().product();
        if batch_count == 1 {
            return self.gemm_ex(
                RowMajorGemmConfig {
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
                &a_f16,
                &b_f16,
                &mut out_f16,
            );
        }
        self.gemm_strided_batched_ex(
            RowMajorBatchedGemmConfig {
                gemm: RowMajorGemmConfig {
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
                batch_count,
                stride_a: m * k,
                stride_b: k * n,
                stride_c: m * n,
            },
            &a_f16,
            &b_f16,
            &mut out_f16,
        )
    }

    /// ONNX `Gemm`: `Y = alpha * opA(A) * opB(B) + beta * C`.
    ///
    /// Supports `C = None`, `beta = 0.0`, or 2D `C` matching `out` shape `[M, N]`.
    /// Note: ONNX 1D `[N]` bias broadcast requires the Stage 2.2 bias-add kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &self,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
        c: Option<&TensorView<'_>>,
        out: &mut TensorViewMut<'_>,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        let a_shape = a.tensor_shape();
        let b_shape = b.tensor_shape();
        let out_shape = out.tensor_shape();
        let a_shape = a_shape.as_slice();
        let b_shape = b_shape.as_slice();
        let out_shape = out_shape.as_slice();
        ensure!(
            a_shape.len() == 2 && b_shape.len() == 2 && out_shape.len() == 2,
            "Gemm requires 2D tensors, got {:?}, {:?}, {:?}",
            a_shape,
            b_shape,
            out_shape
        );

        let (m, k_a) = if trans_a {
            (a_shape[1], a_shape[0])
        } else {
            (a_shape[0], a_shape[1])
        };
        let (k_b, n) = if trans_b {
            (b_shape[1], b_shape[0])
        } else {
            (b_shape[0], b_shape[1])
        };
        ensure!(
            k_a == k_b && out_shape == [m, n],
            "Gemm dimension mismatch: A={:?} (transA={trans_a}), B={:?} (transB={trans_b}), out={:?}",
            a_shape,
            b_shape,
            out_shape
        );

        let eff_beta = match c {
            Some(c_view) if beta != 0.0 => {
                if c_view.shape() == [m, n] {
                    let c_f16 = c_view.as_f16()?;
                    let mut out_f16 = out.as_f16_mut()?;
                    self.stream.memcpy_dtod(&c_f16, &mut out_f16)?;
                    beta
                } else {
                    bail!(
                        "Gemm bias shape {:?} requires 1D broadcast kernel (Stage 2.2); pass C=None or beta=0.0 in Stage 2.1",
                        c_view.shape()
                    );
                }
            }
            _ => 0.0,
        };

        let a_f16 = a.as_f16()?;
        let b_f16 = b.as_f16()?;
        let mut out_f16 = out.as_f16_mut()?;

        self.gemm_ex(
            RowMajorGemmConfig {
                trans_a,
                trans_b,
                m,
                n,
                k: k_a,
                lda: a_shape[1],
                ldb: b_shape[1],
                ldc: n,
                alpha,
                beta: eff_beta,
            },
            &a_f16,
            &b_f16,
            &mut out_f16,
        )
    }
}

const fn cublas_op(trans: bool) -> sys::cublasOperation_t {
    if trans {
        sys::cublasOperation_t::CUBLAS_OP_T
    } else {
        sys::cublasOperation_t::CUBLAS_OP_N
    }
}

fn scalar_ptrs(
    precision: ComputePrecision,
    alpha_f32: &f32,
    beta_f32: &f32,
    alpha_f16: &half::f16,
    beta_f16: &half::f16,
) -> (*const c_void, *const c_void) {
    match precision {
        ComputePrecision::F32Accum => (
            (alpha_f32 as *const f32).cast(),
            (beta_f32 as *const f32).cast(),
        ),
        ComputePrecision::F16Accum => (
            (alpha_f16 as *const half::f16).cast(),
            (beta_f16 as *const half::f16).cast(),
        ),
    }
}

fn to_c_int(val: usize, name: &str) -> Result<c_int> {
    c_int::try_from(val).map_err(|_| anyhow::anyhow!("{name}={val} overflows c_int"))
}

fn to_c_longlong(val: usize, name: &str) -> Result<c_longlong> {
    c_longlong::try_from(val).map_err(|_| anyhow::anyhow!("{name}={val} overflows c_longlong"))
}

fn min_matrix_elems(rows: usize, cols: usize, ld: usize) -> Result<usize> {
    ensure!(ld >= cols, "leading dimension {ld} < cols {cols}");
    if rows == 0 || cols == 0 {
        return Ok(0);
    }
    Ok((rows - 1) * ld + cols)
}

fn validate_gemm_dims(
    cfg: &RowMajorGemmConfig,
    a_len: usize,
    b_len: usize,
    c_len: usize,
) -> Result<()> {
    let (a_rows, a_cols) = if cfg.trans_a {
        (cfg.k, cfg.m)
    } else {
        (cfg.m, cfg.k)
    };
    let (b_rows, b_cols) = if cfg.trans_b {
        (cfg.n, cfg.k)
    } else {
        (cfg.k, cfg.n)
    };
    let req_a = min_matrix_elems(a_rows, a_cols, cfg.lda)?;
    let req_b = min_matrix_elems(b_rows, b_cols, cfg.ldb)?;
    let req_c = min_matrix_elems(cfg.m, cfg.n, cfg.ldc)?;
    ensure!(a_len >= req_a, "A buffer too small: {a_len} < {req_a}");
    ensure!(b_len >= req_b, "B buffer too small: {b_len} < {req_b}");
    ensure!(c_len >= req_c, "C buffer too small: {c_len} < {req_c}");
    Ok(())
}

fn validate_batched_gemm_dims(
    cfg: &RowMajorBatchedGemmConfig,
    a_len: usize,
    b_len: usize,
    c_len: usize,
) -> Result<()> {
    let (a_rows, a_cols) = if cfg.gemm.trans_a {
        (cfg.gemm.k, cfg.gemm.m)
    } else {
        (cfg.gemm.m, cfg.gemm.k)
    };
    let (b_rows, b_cols) = if cfg.gemm.trans_b {
        (cfg.gemm.n, cfg.gemm.k)
    } else {
        (cfg.gemm.k, cfg.gemm.n)
    };
    let req_a_single = min_matrix_elems(a_rows, a_cols, cfg.gemm.lda)?;
    let req_b_single = min_matrix_elems(b_rows, b_cols, cfg.gemm.ldb)?;
    let req_c_single = min_matrix_elems(cfg.gemm.m, cfg.gemm.n, cfg.gemm.ldc)?;

    let req_a = (cfg.batch_count - 1) * cfg.stride_a + req_a_single;
    let req_b = (cfg.batch_count - 1) * cfg.stride_b + req_b_single;
    let req_c = (cfg.batch_count - 1) * cfg.stride_c + req_c_single;

    ensure!(a_len >= req_a, "batched A buffer too small: {a_len} < {req_a}");
    ensure!(b_len >= req_b, "batched B buffer too small: {b_len} < {req_b}");
    ensure!(c_len >= req_c, "batched C buffer too small: {c_len} < {req_c}");
    Ok(())
}
