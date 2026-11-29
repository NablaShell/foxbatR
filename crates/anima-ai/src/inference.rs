//! Pure-Rust GPU AI segmentation engine built on `burn` (`burn-wgpu` / `burn-cuda`)
//! with `burn-onnx` (`ModelGen`) compiled ISNet-Anime (512x512 & 1024x1024), FP16 support,
//! batch inference, and `fast_image_resize` SIMD preprocessing.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
pub use burn::backend::Backend as BurnBackend;
use burn::tensor::{Device, DeviceKind, FloatDType, IntDType, Tensor, TensorData};
use burn_store::{BurnpackStore, HalfPrecisionAdapter, ModuleSnapshot};
use fast_image_resize::images::{Image, ImageRef, TypedImage, TypedImageRef};
use fast_image_resize::{pixels, FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use serde::{Deserialize, Serialize};

#[allow(clippy::all, dead_code, unused_imports, unused_variables)]
mod generated_isnet_anime_1024 {
    include!(concat!(env!("OUT_DIR"), "/model/isnet-anime_1024.rs"));
}

#[allow(clippy::all, dead_code, unused_imports, unused_variables)]
mod generated_isnet_anime_512 {
    include!(concat!(env!("OUT_DIR"), "/model/isnet-anime_512.rs"));
}

use generated_isnet_anime_1024::Model as IsNetAnime1024Model;
use generated_isnet_anime_512::Model as IsNetAnime512Model;

const DEFAULT_BPK_FILENAME: &str = "isnet-anime_1024.bpk";

/// Inference grid resolution for ISNet-Anime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum InferenceResolution {
    /// Fast 512x512 grid (~4x fewer pixels, ideal for video and animations).
    Fast512,
    /// Detailed 1024x1024 grid (ideal for still images and fine edges).
    #[default]
    Detailed1024,
}

impl InferenceResolution {
    pub fn side(self) -> u32 {
        match self {
            Self::Fast512 => 512,
            Self::Detailed1024 => 1024,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fast512 => "512×512 (Быстро — видео/GIF)",
            Self::Detailed1024 => "1024×1024 (Детально — статика)",
        }
    }
}

enum LoadedModel {
    Res512(IsNetAnime512Model),
    Res1024(IsNetAnime1024Model),
}

impl LoadedModel {
    fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        match self {
            Self::Res512(m) => m.forward(input),
            Self::Res1024(m) => m.forward(input),
        }
    }
}

/// Active Burn execution backend selected for inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutionBackend {
    #[default]
    None,
    Wgpu,
    Cuda,
    Cpu,
}

impl ExecutionBackend {
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "Not loaded",
            Self::Wgpu => "WGPU (Vulkan / DX12 / Metal)",
            Self::Cuda => "CUDA",
            Self::Cpu => "CPU",
        }
    }

    pub fn is_gpu(self) -> bool {
        matches!(self, Self::Wgpu | Self::Cuda)
    }
}

/// Supported model architecture / preprocessing presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ModelKind {
    #[default]
    Auto,
    IsNetAnime,
    Rmbg14,
    Rmbg20,
}

impl ModelKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (ISNet-Anime)",
            Self::IsNetAnime => "ISNet-Anime ([0..1] - mean)",
            Self::Rmbg14 => "RMBG-1.4 ([0..1] compat)",
            Self::Rmbg20 => "RMBG-2.0 ([0..1] compat)",
        }
    }

    pub fn default_size(self) -> (u32, u32) {
        (1024, 1024)
    }
}

/// Generic backend abstraction built on top of [`burn::backend::Backend`].
pub trait SegmentationBackend: Send + Sync {
    type Backend: BurnBackend;

    fn execution_backend(&self) -> ExecutionBackend;
    fn create_device(&self) -> Result<(Device, String, bool)>;
    fn describe(&self) -> &'static str;
}

/// Initialize the default Burn [`Device`] generically for any [`burn::backend::Backend`]
/// whose device converts into Burn's runtime-dispatched [`Device`].
pub fn init_backend_device<B: BurnBackend>() -> Device
where
    B::Device: Into<Device>,
{
    B::Device::default().into()
}

fn configure_cubecl_runtime() {
    use burn::cubecl::config::{
        autotune::AutotuneLevel, cache::CacheConfig, CubeClRuntimeConfig, RuntimeConfig,
    };
    let mut cfg = CubeClRuntimeConfig::default();
    // Persist compiled SPIR-V / PTX shaders and autotune winners to `~/.cache/cubecl` across runs.
    cfg.compilation.cache = true;
    cfg.environment.path = CacheConfig::Global;
    // Fast Minimal autotune (1 fixed sample per candidate, cached persistently on disk) so
    // convolutions pick tiled GEMM / im2col / CMMA instead of slow naive direct loops.
    cfg.autotune.level = AutotuneLevel::Minimal;
    cfg.autotune.disable_cache = false;
    cfg.autotune.bench.min_samples = 1;
    cfg.autotune.bench.max_samples = 1;
    cfg.autotune.bench.adaptive = false;
    let _ = CubeClRuntimeConfig::try_set(cfg);
}

fn try_enable_fp16(device: &mut Device, tag: &str) -> bool {
    if std::env::var_os("ANIMA_FORCE_FP32").is_some() {
        log::info!("[{tag}] ANIMA_FORCE_FP32 set; keeping F32");
        return false;
    }
    if !device.supports_dtype(FloatDType::F16) {
        log::info!("[{tag}] F16 not supported by device; keeping F32");
        return false;
    }
    match device.configure((FloatDType::F16, IntDType::I32)) {
        Ok(()) => true,
        Err(err) => {
            let current_f16 = device.settings().float_dtype == FloatDType::F16;
            if !current_f16 {
                log::warn!("[{tag}] could not configure F16 default dtype ({err}); using F32");
            }
            current_f16
        }
    }
}

#[cfg(feature = "wgpu")]
static WGPU_DEVICE_CACHE: OnceLock<(Device, String, bool)> = OnceLock::new();
#[cfg(feature = "wgpu")]
static WGPU_INIT_LOCK: Mutex<()> = Mutex::new(());

/// Default universal GPU backend using `burn-wgpu` (pure `burn_wgpu::Wgpu`, no `Autodiff`).
#[cfg(feature = "wgpu")]
#[derive(Debug, Default, Clone, Copy)]
pub struct WgpuSegmentationBackend;

#[cfg(feature = "wgpu")]
impl SegmentationBackend for WgpuSegmentationBackend {
    type Backend = burn_wgpu::Wgpu;

    fn execution_backend(&self) -> ExecutionBackend {
        ExecutionBackend::Wgpu
    }

    fn create_device(&self) -> Result<(Device, String, bool)> {
        let _guard = WGPU_INIT_LOCK.lock().ok();
        if let Some((dev, info, use_f16)) = WGPU_DEVICE_CACHE.get() {
            return Ok((dev.clone(), info.clone(), *use_f16));
        }

        configure_cubecl_runtime();

        // Try DiscreteGpu(0) first so we never silently run on llvmpipe / software rasterizer
        // when a discrete GPU is available; fall back to DefaultDevice (e.g. iGPU / Apple Silicon).
        let (mut device, setup, selected_kind) = match Device::wgpu_options()
            .device_kind(DeviceKind::DiscreteGpu(0))
            .tasks_max(64)
            .init_with_setup()
        {
            Ok((dev, setup)) => (dev, setup, "DiscreteGpu(0)"),
            Err(discrete_err) => {
                log::warn!(
                    "[burn-wgpu] DiscreteGpu(0) unavailable ({discrete_err}); trying DefaultDevice"
                );
                let (dev, setup) = Device::wgpu_options()
                    .device_kind(DeviceKind::DefaultDevice)
                    .tasks_max(64)
                    .init_with_setup()
                    .map_err(|e| anyhow!("WGPU device initialization failed: {e}"))?;
                (dev, setup, "DefaultDevice")
            }
        };

        let use_f16 = try_enable_fp16(&mut device, "burn-wgpu");

        let info = setup.adapter.get_info();
        let is_cpu = info.device_type == burn::tensor::wgpu::wgpu::DeviceType::Cpu;
        let adapter_summary = format!(
            "adapter={:?}, device_type={:?}, backend={:?}, driver={} ({}), selector={}, dtype={}, autodiff={}",
            info.name,
            info.device_type,
            info.backend,
            info.driver,
            info.driver_info,
            selected_kind,
            if use_f16 { "f16" } else { "f32" },
            device.is_autodiff(),
        );
        log::info!("[burn-wgpu] {adapter_summary}");
        eprintln!("[burn-wgpu] {adapter_summary}");
        if is_cpu {
            log::warn!(
                "[burn-wgpu] WARNING: WGPU selected software CPU adapter ({:?}) instead of hardware GPU!",
                info.name
            );
            eprintln!(
                "[burn-wgpu] WARNING: WGPU selected software CPU adapter ({:?}) instead of hardware GPU!",
                info.name
            );
        }

        let _ = WGPU_DEVICE_CACHE.set((device.clone(), adapter_summary.clone(), use_f16));
        Ok((device, adapter_summary, use_f16))
    }

    fn describe(&self) -> &'static str {
        "burn-wgpu (Vulkan / DX12 / Metal, FP16, no-autodiff, persistent SPIR-V cache)"
    }
}

/// Optional NVIDIA CUDA backend enabled via the `cuda` Cargo feature (pure `burn_cuda::Cuda`, no `Autodiff`).
#[cfg(feature = "cuda")]
static CUDA_DEVICE_CACHE: OnceLock<(Device, String, bool)> = OnceLock::new();
#[cfg(feature = "cuda")]
static CUDA_INIT_LOCK: Mutex<()> = Mutex::new(());

#[cfg(feature = "cuda")]
#[derive(Debug, Default, Clone, Copy)]
pub struct CudaSegmentationBackend;

#[cfg(feature = "cuda")]
impl SegmentationBackend for CudaSegmentationBackend {
    type Backend = burn_cuda::Cuda;

    fn execution_backend(&self) -> ExecutionBackend {
        ExecutionBackend::Cuda
    }

    fn create_device(&self) -> Result<(Device, String, bool)> {
        let _guard = CUDA_INIT_LOCK.lock().ok();
        if let Some((dev, info, use_f16)) = CUDA_DEVICE_CACHE.get() {
            return Ok((dev.clone(), info.clone(), *use_f16));
        }

        configure_cubecl_runtime();
        let dev = burn_cuda::CudaDevice::default();
        let mut device = Device::from(dev);
        let use_f16 = try_enable_fp16(&mut device, "burn-cuda");
        // Probe libcuda.so + NVPTX libdevice (exp/sigmoid) before committing to CUDA,
        // so machines with only driver libcuda.so (without CUDA toolkit libdevice.10.bc)
        // fall back cleanly to burn-wgpu instead of failing mid-inference.
        device
            .sync()
            .map_err(|e| anyhow!("CUDA device probe failed: {e}"))?;
        let mut probe = Tensor::<1>::from_data(TensorData::new(vec![0.0f32], [1]), &device);
        if use_f16 {
            probe = probe.cast(FloatDType::F16);
        }
        probe
            .exp()
            .try_into_data()
            .map_err(|e| anyhow!("CUDA kernel/libdevice probe failed: {e}"))?;
        let summary = format!(
            "CUDA device={device:?}, dtype={}, autodiff={}",
            if use_f16 { "f16" } else { "f32" },
            device.is_autodiff()
        );
        log::info!("[burn-cuda] {summary}");
        eprintln!("[burn-cuda] {summary}");
        let _ = CUDA_DEVICE_CACHE.set((device.clone(), summary.clone(), use_f16));
        Ok((device, summary, use_f16))
    }

    fn describe(&self) -> &'static str {
        "burn-cuda (NVIDIA libcuda.so, FP16, no-autodiff)"
    }
}

/// Select and initialize the default Burn GPU device:
/// tries `burn-cuda` on NVIDIA when the `cuda` feature is enabled, falling back to `burn-wgpu`.
pub fn default_burn_device() -> Result<(Device, ExecutionBackend, &'static str, String, bool)> {
    #[cfg(feature = "cuda")]
    {
        let backend = CudaSegmentationBackend;
        match backend.create_device() {
            Ok((device, adapter_info, use_f16)) => {
                return Ok((
                    device,
                    backend.execution_backend(),
                    backend.describe(),
                    adapter_info,
                    use_f16,
                ));
            }
            Err(err) => {
                log::warn!("[burn-cuda] CUDA unavailable ({err}); falling back to burn-wgpu");
                eprintln!("[burn-cuda] CUDA unavailable ({err}); falling back to burn-wgpu");
            }
        }
    }
    #[cfg(feature = "wgpu")]
    {
        let backend = WgpuSegmentationBackend;
        let (device, adapter_info, use_f16) = backend.create_device()?;
        return Ok((
            device,
            backend.execution_backend(),
            backend.describe(),
            adapter_info,
            use_f16,
        ));
    }
    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    {
        Err(anyhow!(
            "No Burn backend feature enabled in anima-ai (enable `wgpu` or `cuda`)"
        ))
    }
}

/// Lazy pure-Rust Burn model holder. Call [`Self::unload`] to drop the model and free GPU memory.
pub struct AiSessionManager {
    device: Option<Device>,
    model: Option<LoadedModel>,
    loaded_key: Option<(PathBuf, ModelKind, InferenceResolution)>,
    detected_kind: Option<ModelKind>,
    active_resolution: InferenceResolution,
    active_backend: ExecutionBackend,
    use_f16: bool,
    diagnostics: Vec<String>,
    provider_summary: String,
    resizer: Resizer,
}

impl Default for AiSessionManager {
    fn default() -> Self {
        Self::new()
    }
}

impl AiSessionManager {
    pub fn new() -> Self {
        Self {
            device: None,
            model: None,
            loaded_key: None,
            detected_kind: None,
            active_resolution: InferenceResolution::Detailed1024,
            active_backend: ExecutionBackend::None,
            use_f16: false,
            diagnostics: Vec::new(),
            provider_summary: "not loaded".to_string(),
            resizer: Resizer::new(),
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.model.is_some()
    }

    pub fn provider_summary(&self) -> &str {
        &self.provider_summary
    }

    pub fn active_backend(&self) -> ExecutionBackend {
        self.active_backend
    }

    pub fn ep_diagnostics(&self) -> &[String] {
        &self.diagnostics
    }

    pub fn detected_kind(&self) -> Option<ModelKind> {
        self.detected_kind
    }

    pub fn is_f16(&self) -> bool {
        self.use_f16
    }

    pub fn active_resolution(&self) -> InferenceResolution {
        self.active_resolution
    }

    /// Release the loaded Burn model and GPU allocations immediately.
    pub fn unload(&mut self) {
        self.model = None;
        self.device = None;
        self.loaded_key = None;
        self.detected_kind = None;
        self.active_backend = ExecutionBackend::None;
        self.use_f16 = false;
        self.provider_summary = "unloaded (VRAM freed)".to_string();
    }

    /// Lazily initialize the Burn GPU device and load `.bpk` weights for the requested resolution.
    pub fn ensure_loaded(
        &mut self,
        weights_path: &Path,
        kind: ModelKind,
        resolution: InferenceResolution,
    ) -> Result<()> {
        let resolved_path = if weights_path.as_os_str().is_empty() {
            detect_model_weights(None).ok_or_else(|| {
                anyhow!(
                    "Could not find {DEFAULT_BPK_FILENAME}. Build crate or select .bpk weights file."
                )
            })?
        } else {
            weights_path.to_path_buf()
        };

        if let Some((ref cur_path, cur_kind, cur_res)) = self.loaded_key {
            if self.model.is_some()
                && cur_path == &resolved_path
                && cur_kind == kind
                && cur_res == resolution
            {
                return Ok(());
            }
        }
        if !resolved_path.is_file() {
            return Err(anyhow!(
                "Burn weights file (.bpk) not found: {}",
                resolved_path.display()
            ));
        }

        let t0 = Instant::now();
        let (device, backend, desc, adapter_info, use_f16) = default_burn_device()?;
        let t_device = t0.elapsed();

        if device.is_autodiff() {
            return Err(anyhow!(
                "Inference device unexpectedly has Autodiff enabled"
            ));
        }

        let t_load_start = Instant::now();
        let mut store = BurnpackStore::from_file(&resolved_path);
        if use_f16 {
            store = store.with_from_adapter(HalfPrecisionAdapter::new());
        }

        let (model, apply_res) = match resolution {
            InferenceResolution::Fast512 => {
                let mut m = IsNetAnime512Model::new(&device);
                let res = m.load_from(&mut store).map_err(|e| {
                    anyhow!(
                        "failed to load burnpack weights {}: {e}",
                        resolved_path.display()
                    )
                })?;
                (LoadedModel::Res512(m), res)
            }
            InferenceResolution::Detailed1024 => {
                let mut m = IsNetAnime1024Model::new(&device);
                let res = m.load_from(&mut store).map_err(|e| {
                    anyhow!(
                        "failed to load burnpack weights {}: {e}",
                        resolved_path.display()
                    )
                })?;
                (LoadedModel::Res1024(m), res)
            }
        };

        if !apply_res.errors.is_empty() {
            return Err(anyhow!(
                "errors loading burnpack weights {}: {:?}",
                resolved_path.display(),
                apply_res.errors
            ));
        }
        if !apply_res.missing.is_empty() {
            return Err(anyhow!(
                "missing tensors in burnpack weights {}: {} missing",
                resolved_path.display(),
                apply_res.missing.len()
            ));
        }
        let t_load = t_load_start.elapsed();

        let effective = match kind {
            ModelKind::Auto => ModelKind::IsNetAnime,
            other => other,
        };

        let diags = vec![
            format!("Burn backend: {} ({desc})", backend.label()),
            adapter_info.clone(),
            format!(
                "Grid: {}x{}, Precision: {}",
                resolution.side(),
                resolution.side(),
                if use_f16 { "FP16 (half::f16)" } else { "FP32" }
            ),
            format!(
                "Weights (.bpk): {} ({} tensors loaded)",
                resolved_path.display(),
                apply_res.applied.len()
            ),
            format!(
                "Init timing: device={:.1}ms, load_weights={:.1}ms",
                t_device.as_secs_f64() * 1000.0,
                t_load.as_secs_f64() * 1000.0,
            ),
        ];
        log::info!("[burn] {}", diags.join(" | "));
        eprintln!(
            "[burn] ensure_loaded ({}x{}, {}): device={:.1}ms, load_weights={:.1}ms ({} tensors) | {adapter_info}",
            resolution.side(),
            resolution.side(),
            if use_f16 { "f16" } else { "f32" },
            t_device.as_secs_f64() * 1000.0,
            t_load.as_secs_f64() * 1000.0,
            apply_res.applied.len(),
        );

        self.device = Some(device);
        self.model = Some(model);
        self.loaded_key = Some((resolved_path.clone(), kind, resolution));
        self.detected_kind = Some(effective);
        self.active_resolution = resolution;
        self.active_backend = backend;
        self.use_f16 = use_f16;
        self.diagnostics = diags;
        self.provider_summary = format!(
            "loaded {} [{} {}×{} {} | {}]",
            resolved_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(DEFAULT_BPK_FILENAME),
            effective.label(),
            resolution.side(),
            resolution.side(),
            if use_f16 { "FP16" } else { "FP32" },
            backend.label()
        );
        Ok(())
    }

    /// Run single-frame segmentation/matting on `rgba` (`src_w x src_h`) and return `(mask_f32, mask_w, mask_h)`.
    pub fn infer_mask(
        &mut self,
        rgba: &[u8],
        src_w: u32,
        src_h: u32,
        kind: ModelKind,
    ) -> Result<(Vec<f32>, u32, u32)> {
        let mut results = self.infer_mask_batch(&[(rgba, src_w, src_h)], kind)?;
        results
            .pop()
            .ok_or_else(|| anyhow!("infer_mask_batch returned empty result"))
    }

    /// Run batched GPU inference on `frames` (`&[(rgba, src_w, src_h)]`) in a single
    /// `[B, 3, H, W]` `model.forward` call so GPU cores stay saturated on video/GIF workloads.
    pub fn infer_mask_batch(
        &mut self,
        frames: &[(&[u8], u32, u32)],
        kind: ModelKind,
    ) -> Result<Vec<(Vec<f32>, u32, u32)>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let device = self
            .device
            .as_ref()
            .ok_or_else(|| anyhow!("Burn device is not initialized"))?;
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| anyhow!("Burn model is not loaded"))?;

        let effective_kind = match kind {
            ModelKind::Auto => self.detected_kind.unwrap_or(ModelKind::IsNetAnime),
            other => other,
        };
        let side = self.active_resolution.side();
        let target_w = side;
        let target_h = side;
        let batch_len = frames.len();
        let plane = (target_w as usize) * (target_h as usize);
        let frame_floats = 3 * plane;

        let t_resize_start = Instant::now();
        let mut batch_nchw = vec![0.0f32; batch_len * frame_floats];
        let mut dst_img = Image::new(target_w, target_h, PixelType::U8x4);
        for (b, &(rgba, src_w, src_h)) in frames.iter().enumerate() {
            let src_view = ImageRef::new(src_w, src_h, rgba, PixelType::U8x4)
                .context("invalid RGBA buffer for resize")?;
            self.resizer
                .resize(
                    &src_view,
                    &mut dst_img,
                    &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear)),
                )
                .context("fast_image_resize failed")?;
            let dst_slice = &mut batch_nchw[b * frame_floats..(b + 1) * frame_floats];
            write_normalized_nchw(dst_img.buffer(), target_w, target_h, effective_kind, dst_slice);
        }
        let t_resize = t_resize_start.elapsed();

        let t_tensor_start = Instant::now();
        let mut input = Tensor::<4>::from_data(
            TensorData::new(
                batch_nchw,
                [batch_len, 3, target_h as usize, target_w as usize],
            ),
            device,
        );
        if self.use_f16 {
            input = input.cast(FloatDType::F16);
        }
        let t_tensor = t_tensor_start.elapsed();

        let t_forward_start = Instant::now();
        let output = model.forward(input);
        let _ = device.sync();
        let t_forward = t_forward_start.elapsed();

        let t_readback_start = Instant::now();
        let out_shape = output.dims();
        let out_h = out_shape[2] as u32;
        let out_w = out_shape[3] as u32;
        let mask_stride = (out_h as usize) * (out_w as usize);
        let all_masks = output
            .try_into_data()
            .map_err(|e| anyhow!("Burn GPU output readback failed: {e}"))?
            .convert::<f32>()
            .try_into_vec::<f32>()
            .map_err(|e| anyhow!("extract Burn output tensor failed: {e:?}"))?;

        let mut results = Vec::with_capacity(batch_len);
        for b in 0..batch_len {
            let start = b * mask_stride;
            let end = start + mask_stride;
            let mut mask_vec = all_masks
                .get(start..end)
                .ok_or_else(|| anyhow!("Burn batch output shorter than expected"))?
                .to_vec();
            normalize_mask_values(&mut mask_vec);
            results.push((mask_vec, out_w, out_h));
        }
        let t_readback = t_readback_start.elapsed();

        let total = t_resize + t_tensor + t_forward + t_readback;
        let per_frame_ms = (total.as_secs_f64() * 1000.0) / (batch_len as f64);
        let profile_msg = format!(
            "infer_mask_batch (B={batch_len}, {}x{}, {}): resize={:.1}ms, from_data={:.1}ms, forward+sync={:.1}ms, into_data={:.1}ms, total={:.1}ms ({per_frame_ms:.1}ms/frame)",
            target_w,
            target_h,
            if self.use_f16 { "f16" } else { "f32" },
            t_resize.as_secs_f64() * 1000.0,
            t_tensor.as_secs_f64() * 1000.0,
            t_forward.as_secs_f64() * 1000.0,
            t_readback.as_secs_f64() * 1000.0,
            total.as_secs_f64() * 1000.0,
        );
        log::info!("[burn-prof] {profile_msg}");
        eprintln!("[burn-prof] {profile_msg}");

        Ok(results)
    }

    /// Run single-frame segmentation/matting on `rgba` (`src_w x src_h`) and return
    /// the raw `[0.0, 1.0]` probability mask upscaled to `(src_w, src_h)` for fast
    /// live post-processing preview without re-running the neural network on slider tweaks.
    pub fn infer_single_frame_raw_mask(
        &mut self,
        weights_path: &Path,
        kind: ModelKind,
        resolution: InferenceResolution,
        rgba: &[u8],
        src_w: u32,
        src_h: u32,
    ) -> Result<Vec<f32>> {
        self.ensure_loaded(weights_path, kind, resolution)?;
        let (mask, mw, mh) = self.infer_mask(rgba, src_w, src_h, kind)?;
        resize_mask_f32(&mut self.resizer, &mask, mw, mh, src_w, src_h)
    }
}

/// Find the highest-priority existing Burn weights file (`isnet-anime_1024.bpk`) on this system.
pub fn detect_model_weights(override_path: Option<&Path>) -> Option<PathBuf> {
    discover_model_weights(override_path)
        .into_iter()
        .find(|p| p.is_file())
}

/// Ordered candidate paths for Burn `.bpk` weights across overrides, executable directories,
/// workspace `models/`, build-time `OUT_DIR`, and XDG data directories.
pub fn discover_model_weights(override_path: Option<&Path>) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    let mut seen = HashSet::new();
    let mut push = |p: PathBuf| {
        if seen.insert(p.clone()) {
            candidates.push(p);
        }
    };

    if let Some(p) = override_path.filter(|p| !p.as_os_str().is_empty()) {
        push(p.to_path_buf());
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            push(dir.join(DEFAULT_BPK_FILENAME));
            push(dir.join("models").join(DEFAULT_BPK_FILENAME));
            if let Some(parent) = dir.parent() {
                push(parent.join(DEFAULT_BPK_FILENAME));
                push(parent.join("models").join(DEFAULT_BPK_FILENAME));
            }
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        push(cwd.join(DEFAULT_BPK_FILENAME));
        push(cwd.join("models").join(DEFAULT_BPK_FILENAME));
        push(cwd.join("crates/anima-ai/models").join(DEFAULT_BPK_FILENAME));
    }

    push(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join(DEFAULT_BPK_FILENAME),
    );

    if let Some(default_bpk) = option_env!("ANIMA_DEFAULT_BPK_PATH") {
        if !default_bpk.is_empty() {
            push(PathBuf::from(default_bpk));
        }
    }

    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|s| !s.is_empty()) {
        push(PathBuf::from(xdg).join("anima-ai").join(DEFAULT_BPK_FILENAME));
    }
    if let Some(home) = std::env::var_os("HOME").filter(|s| !s.is_empty()) {
        push(
            PathBuf::from(home)
                .join(".local/share/anima-ai")
                .join(DEFAULT_BPK_FILENAME),
        );
    }

    candidates
}

/// Resize a single-channel `f32` mask from `(src_w, src_h)` to `(dst_w, dst_h)` using SIMD bilinear filter.
pub fn resize_mask_f32(
    resizer: &mut Resizer,
    mask: &[f32],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<f32>> {
    if src_w == dst_w && src_h == dst_h {
        return Ok(mask.to_vec());
    }
    let src_pixels: Vec<pixels::F32> = mask.iter().map(|&v| pixels::F32::new(v)).collect();
    let src_view = TypedImageRef::new(src_w, src_h, &src_pixels)
        .map_err(|e| anyhow!("mask src image invalid: {e:?}"))?;
    let mut dst_pixels = vec![pixels::F32::new(0.0); (dst_w * dst_h) as usize];
    let mut dst_view = TypedImage::from_pixels_slice(dst_w, dst_h, &mut dst_pixels)
        .map_err(|e| anyhow!("mask dst image invalid: {e:?}"))?;

    resizer
        .resize_typed(
            &src_view,
            &mut dst_view,
            &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear)),
        )
        .map_err(|e| anyhow!("mask resize failed: {e}"))?;

    Ok(dst_pixels
        .into_iter()
        .map(|p| p.0.clamp(0.0, 1.0))
        .collect())
}

fn write_normalized_nchw(rgba: &[u8], w: u32, h: u32, kind: ModelKind, out: &mut [f32]) {
    let wu = w as usize;
    let hu = h as usize;
    let plane = wu * hu;
    debug_assert_eq!(out.len(), 3 * plane);
    let (r_plane, rest) = out.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);

    let (mean, std) = match kind {
        ModelKind::Auto | ModelKind::IsNetAnime => ([0.485f32, 0.456, 0.406], [1.0f32, 1.0, 1.0]),
        ModelKind::Rmbg14 | ModelKind::Rmbg20 => ([0.5f32, 0.5, 0.5], [1.0f32, 1.0, 1.0]),
    };

    for idx in 0..plane {
        let off = idx * 4;
        r_plane[idx] = (rgba[off] as f32 / 255.0 - mean[0]) / std[0];
        g_plane[idx] = (rgba[off + 1] as f32 / 255.0 - mean[1]) / std[1];
        b_plane[idx] = (rgba[off + 2] as f32 / 255.0 - mean[2]) / std[2];
    }
}

#[cfg(test)]
fn normalize_to_nchw(rgba: &[u8], w: u32, h: u32, kind: ModelKind) -> Vec<f32> {
    let mut out = vec![0.0f32; 3 * (w as usize) * (h as usize)];
    write_normalized_nchw(rgba, w, h, kind, &mut out);
    out
}

#[inline]
fn normalize_mask_values(data: &mut [f32]) {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in data.iter() {
        if v.is_finite() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    if min_v < -0.05 || max_v > 1.05 {
        for v in data.iter_mut() {
            let x = v.clamp(-60.0, 60.0);
            *v = (1.0 / (1.0 + (-x).exp())).clamp(0.0, 1.0);
        }
    } else {
        for v in data.iter_mut() {
            *v = v.clamp(0.0, 1.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn execution_backend_labels_and_gpu_flags_match() {
        assert_eq!(ExecutionBackend::None.label(), "Not loaded");
        assert!(!ExecutionBackend::None.is_gpu());
        assert_eq!(ExecutionBackend::Cpu.label(), "CPU");
        assert!(!ExecutionBackend::Cpu.is_gpu());
        assert_eq!(
            ExecutionBackend::Wgpu.label(),
            "WGPU (Vulkan / DX12 / Metal)"
        );
        assert!(ExecutionBackend::Wgpu.is_gpu());
        assert_eq!(ExecutionBackend::Cuda.label(), "CUDA");
        assert!(ExecutionBackend::Cuda.is_gpu());
    }

    #[test]
    fn sigmoid_normalizes_logits_and_preserves_probs() {
        let mut logits = vec![-10.0, 0.0, 10.0];
        normalize_mask_values(&mut logits);
        assert!(logits[0] < 0.001);
        assert!((logits[1] - 0.5).abs() < 1e-5);
        assert!(logits[2] > 0.999);

        let mut probs = vec![0.0, 0.5, 1.0];
        normalize_mask_values(&mut probs);
        assert_eq!(probs, vec![0.0, 0.5, 1.0]);
    }

    #[test]
    fn nchw_normalization_scales_rgba_planes() {
        let rgba = [255, 128, 0, 255, 0, 255, 64, 128];
        let nchw = normalize_to_nchw(&rgba, 2, 1, ModelKind::IsNetAnime);
        assert_eq!(nchw.len(), 6);
        assert!((nchw[0] - (1.0 - 0.485)).abs() < 1e-5);
        assert!((nchw[1] - (0.0 - 0.485)).abs() < 1e-5);
        assert!((nchw[2] - (128.0 / 255.0 - 0.456)).abs() < 1e-5);
        assert!((nchw[3] - (1.0 - 0.456)).abs() < 1e-5);
        assert!((nchw[4] - (0.0 - 0.406)).abs() < 1e-5);
        assert!((nchw[5] - (64.0 / 255.0 - 0.406)).abs() < 1e-5);
    }

    #[test]
    fn default_burn_weights_file_is_detected() {
        let found = detect_model_weights(None);
        assert!(
            found.is_some(),
            "expected isnet-anime_1024.bpk to be discovered in {:?}",
            discover_model_weights(None)
        );
    }
}
