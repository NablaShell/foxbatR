//! BiRefNet-ToonOut CUDA AOT lifecycle manager (`BirefNetManager`), lazy VRAM loader,
//! 60-second idle watchdog, ImageNet FP16 preprocessing, and artifact discovery.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};

#[cfg(feature = "birefnet-cuda")]
use anyhow::{ensure, Context};
#[cfg(feature = "birefnet-cuda")]
use birefnet_cuda::{ComputePrecision, GraphExecutor, GraphPlan, StaticArena};
#[cfg(feature = "birefnet-cuda")]
use cudarc::driver::CudaContext;
#[cfg(feature = "birefnet-cuda")]
use fast_image_resize::images::{Image, ImageRef};
#[cfg(feature = "birefnet-cuda")]
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
#[cfg(feature = "birefnet-cuda")]
use half::f16;

#[cfg(feature = "birefnet-cuda")]
use crate::inference::resize_mask_f32;

pub const BIREFNET_INPUT_SIDE: u32 = 1024;
pub const BIREFNET_PLAN_FILENAME: &str = "graph_plan.json";
pub const BIREFNET_WEIGHTS_FILENAME: &str = "weights_fp16.bin";
pub const DEFAULT_BIREFNET_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// Selectable background-removal AI engine in Asset Prep / AI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SegmentationEngine {
    /// Static-arena CUDA/cuBLAS FP16 BiRefNet-ToonOut (sm_75+, ~1.95 GiB VRAM).
    BiRefNetCuda,
    /// Universal Burn WGPU/CUDA ISNet-Anime fallback.
    #[default]
    IsNetAnimeWgpu,
}

impl SegmentationEngine {
    pub fn label(self) -> &'static str {
        match self {
            Self::BiRefNetCuda => "BiRefNet-ToonOut (CUDA AOT)",
            Self::IsNetAnimeWgpu => "ISNet-Anime (WGPU — Universal)",
        }
    }

    pub fn is_compiled(self) -> bool {
        match self {
            Self::BiRefNetCuda => cfg!(feature = "birefnet-cuda"),
            Self::IsNetAnimeWgpu => true,
        }
    }
}

/// Resolved pair of BiRefNet-ToonOut AOT artifacts (`graph_plan.json` + `weights_fp16.bin`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BirefNetArtifacts {
    pub plan_path: PathBuf,
    pub weights_path: PathBuf,
}

/// Resolve `(graph_plan.json, weights_fp16.bin)` from a user-selected directory,
/// `weights_fp16.bin` file, or `graph_plan.json` file.
pub fn resolve_birefnet_artifacts_from(path: &Path) -> Option<BirefNetArtifacts> {
    if path.as_os_str().is_empty() {
        return None;
    }
    if path.is_dir() {
        let plan = path.join(BIREFNET_PLAN_FILENAME);
        let weights = path.join(BIREFNET_WEIGHTS_FILENAME);
        if plan.is_file() && weights.is_file() {
            return Some(BirefNetArtifacts {
                plan_path: plan,
                weights_path: weights,
            });
        }
        return None;
    }
    if path.is_file() {
        let parent = path.parent()?;
        let file_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if file_name.eq_ignore_ascii_case(BIREFNET_PLAN_FILENAME)
            || path.extension().and_then(|e| e.to_str()) == Some("json")
        {
            let weights = parent.join(BIREFNET_WEIGHTS_FILENAME);
            if weights.is_file() {
                return Some(BirefNetArtifacts {
                    plan_path: path.to_path_buf(),
                    weights_path: weights,
                });
            }
        } else {
            let plan = parent.join(BIREFNET_PLAN_FILENAME);
            if plan.is_file() {
                return Some(BirefNetArtifacts {
                    plan_path: plan,
                    weights_path: path.to_path_buf(),
                });
            }
        }
    }
    None
}

/// Discover BiRefNet AOT artifact directories across overrides, environment variables,
/// executable directory, workspace `models/`, XDG data directories, and `$HOME/models`.
pub fn discover_birefnet_candidates(override_path: Option<&Path>) -> Vec<PathBuf> {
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
    if let Some(dir) = std::env::var_os("ANIMA_BIREFNET_DIR").filter(|s| !s.is_empty()) {
        push(PathBuf::from(dir));
    }
    if let Some(plan) = std::env::var_os("ANIMA_BIREFNET_PLAN").filter(|s| !s.is_empty()) {
        push(PathBuf::from(plan));
    }
    if let Some(weights) = std::env::var_os("ANIMA_BIREFNET_WEIGHTS").filter(|s| !s.is_empty()) {
        push(PathBuf::from(weights));
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            push(dir.to_path_buf());
            push(dir.join("models"));
            push(dir.join("models").join("birefnet"));
            if let Some(parent) = dir.parent() {
                push(parent.join("models"));
                push(parent.join("models").join("birefnet"));
            }
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        push(cwd.join("models"));
        push(cwd.join("models").join("birefnet"));
        push(cwd.join("crates/anima-ai/models"));
        push(cwd.join("crates/anima-ai/models/birefnet"));
        push(cwd.join("crates/birefnet-cuda/models"));
    }

    let manifest_models = Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
    push(manifest_models.join("birefnet"));
    push(manifest_models);

    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|s| !s.is_empty()) {
        let base = PathBuf::from(xdg).join("anima-ai");
        push(base.join("birefnet"));
        push(base);
    }
    if let Some(home) = std::env::var_os("HOME").filter(|s| !s.is_empty()) {
        let home_dir = PathBuf::from(home);
        push(home_dir.join(".local/share/anima-ai/birefnet"));
        push(home_dir.join(".local/share/anima-ai"));
        push(home_dir.join("models/birefnet"));
        push(home_dir.join("models/test/build"));
    }

    candidates
}

/// Find the highest-priority existing `(graph_plan.json, weights_fp16.bin)` pair.
pub fn detect_birefnet_artifacts(override_path: Option<&Path>) -> Option<BirefNetArtifacts> {
    if let (Some(plan), Some(weights)) = (
        std::env::var_os("ANIMA_BIREFNET_PLAN").filter(|s| !s.is_empty()),
        std::env::var_os("ANIMA_BIREFNET_WEIGHTS").filter(|s| !s.is_empty()),
    ) {
        let p = PathBuf::from(plan);
        let w = PathBuf::from(weights);
        if p.is_file() && w.is_file() {
            return Some(BirefNetArtifacts {
                plan_path: p,
                weights_path: w,
            });
        }
    }

    discover_birefnet_candidates(override_path)
        .into_iter()
        .find_map(|cand| resolve_birefnet_artifacts_from(&cand))
}

#[cfg(feature = "birefnet-cuda")]
pub struct BirefNetEngine {
    executor: GraphExecutor,
    plan_path: PathBuf,
    weights_path: PathBuf,
    last_used: Instant,
    resizer: Resizer,
}

#[cfg(not(feature = "birefnet-cuda"))]
pub struct BirefNetEngine {
    last_used: Instant,
}

#[cfg_attr(not(feature = "birefnet-cuda"), allow(dead_code))]
struct WatchdogSignal {
    stop: AtomicBool,
    mu: Mutex<()>,
    cv: Condvar,
}

impl WatchdogSignal {
    fn new() -> Self {
        Self {
            stop: AtomicBool::new(false),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    fn wake(&self) {
        self.cv.notify_all();
    }
}

impl Drop for WatchdogSignal {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.cv.notify_all();
    }
}

#[cfg_attr(not(feature = "birefnet-cuda"), allow(dead_code))]
struct BirefNetShared {
    engine: Arc<Mutex<Option<BirefNetEngine>>>,
    loaded: AtomicBool,
    vram_bytes: AtomicUsize,
    idle_timeout: Duration,
    watchdog_running: AtomicBool,
    last_summary: Mutex<String>,
    last_diagnostics: Mutex<Vec<String>>,
    last_used_snapshot: Mutex<Option<Instant>>,
}

/// Lifecycle manager for the `birefnet-cuda` static-arena engine (~1.95 GiB VRAM).
///
/// - **Lazy load**: VRAM arena and `weights_fp16.bin` are allocated only on the first
///   preview or batch-render request.
/// - **Idle watchdog**: Tracks `last_used: Instant` and automatically drops the inner
///   `Option<BirefNetEngine>` to `None` after 60 seconds of inactivity (or immediately
///   on [`Self::unload`]), freeing ~1.95 GiB of GPU memory back to the OS.
#[derive(Clone)]
pub struct BirefNetManager {
    shared: Arc<BirefNetShared>,
    signal: Arc<WatchdogSignal>,
}

impl Default for BirefNetManager {
    fn default() -> Self {
        Self::new()
    }
}

impl BirefNetManager {
    pub fn new() -> Self {
        Self::with_idle_timeout(DEFAULT_BIREFNET_IDLE_TIMEOUT)
    }

    pub fn with_idle_timeout(idle_timeout: Duration) -> Self {
        Self {
            shared: Arc::new(BirefNetShared {
                engine: Arc::new(Mutex::new(None)),
                loaded: AtomicBool::new(false),
                vram_bytes: AtomicUsize::new(0),
                idle_timeout: idle_timeout.max(Duration::from_millis(50)),
                watchdog_running: AtomicBool::new(false),
                last_summary: Mutex::new("not loaded".to_string()),
                last_diagnostics: Mutex::new(Vec::new()),
                last_used_snapshot: Mutex::new(None),
            }),
            signal: Arc::new(WatchdogSignal::new()),
        }
    }

    /// Underlying `Arc<Mutex<Option<BirefNetEngine>>>` handle.
    pub fn engine_arc(&self) -> Arc<Mutex<Option<BirefNetEngine>>> {
        Arc::clone(&self.shared.engine)
    }

    /// Returns `true` when the `birefnet-cuda` feature is compiled in and CUDA device 0 is usable.
    pub fn is_cuda_available() -> bool {
        #[cfg(feature = "birefnet-cuda")]
        {
            CudaContext::new(0).is_ok()
        }
        #[cfg(not(feature = "birefnet-cuda"))]
        {
            false
        }
    }

    /// Returns `true` if the BiRefNet VRAM arena and weights are currently resident on GPU.
    pub fn is_loaded(&self) -> bool {
        self.shared.loaded.load(Ordering::Acquire)
    }

    /// Current device VRAM occupied by BiRefNet in bytes (`0` when unloaded).
    pub fn vram_bytes(&self) -> usize {
        self.shared.vram_bytes.load(Ordering::Acquire)
    }

    /// Configured idle timeout before automatic VRAM eviction (default 60s).
    pub fn idle_timeout(&self) -> Duration {
        self.shared.idle_timeout
    }

    /// Seconds remaining until automatic idle eviction, or `None` if unloaded.
    pub fn idle_remaining_secs(&self) -> Option<u64> {
        if !self.is_loaded() {
            return None;
        }
        let last = self
            .shared
            .last_used_snapshot
            .lock()
            .ok()
            .and_then(|g| *g)?;
        let rem = self.shared.idle_timeout.saturating_sub(last.elapsed());
        Some(rem.as_secs())
    }

    pub fn summary(&self) -> String {
        self.shared
            .last_summary
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "unavailable".to_string())
    }

    pub fn diagnostics(&self) -> Vec<String> {
        self.shared
            .last_diagnostics
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Immediately drop `Option<BirefNetEngine>` to `None`, releasing ~1.95 GiB of VRAM.
    pub fn unload(&self) {
        if let Ok(mut guard) = self.shared.engine.lock() {
            if guard.take().is_some() {
                log::info!("[birefnet-cuda] VRAM arena + weights dropped (VRAM freed)");
                eprintln!("[birefnet-cuda] VRAM arena + weights dropped (VRAM freed)");
            }
            self.mark_unloaded_unlocked("unloaded (VRAM freed)");
        }
        self.signal.wake();
    }

    /// Synchronous check for idle timeout; returns `true` if the engine was evicted.
    pub fn check_idle_unload(&self) -> bool {
        let Ok(mut guard) = self.shared.engine.try_lock() else {
            return false;
        };
        let Some(eng) = guard.as_ref() else {
            return false;
        };
        if eng.last_used.elapsed() >= self.shared.idle_timeout {
            *guard = None;
            self.mark_unloaded_unlocked("auto-unloaded after idle timeout (VRAM freed)");
            log::info!(
                "[birefnet-cuda] Idle watchdog evicted VRAM arena after {:?}",
                self.shared.idle_timeout
            );
            eprintln!(
                "[birefnet-cuda] Idle watchdog evicted VRAM arena after {:?}",
                self.shared.idle_timeout
            );
            self.signal.wake();
            return true;
        }
        false
    }

    fn mark_unloaded_unlocked(&self, summary: &str) {
        self.shared.loaded.store(false, Ordering::Release);
        self.shared.vram_bytes.store(0, Ordering::Release);
        if let Ok(mut last) = self.shared.last_used_snapshot.lock() {
            *last = None;
        }
        if let Ok(mut s) = self.shared.last_summary.lock() {
            *s = summary.to_string();
        }
    }

    #[cfg_attr(not(feature = "birefnet-cuda"), allow(dead_code))]
    fn spawn_watchdog_if_needed(&self) {
        if self
            .shared
            .watchdog_running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }

        let shared_weak: Weak<BirefNetShared> = Arc::downgrade(&self.shared);
        let signal_weak: Weak<WatchdogSignal> = Arc::downgrade(&self.signal);
        let check_interval = (self.shared.idle_timeout / 4)
            .clamp(Duration::from_millis(25), Duration::from_secs(2));

        let spawned = std::thread::Builder::new()
            .name("anima-birefnet-watchdog".to_string())
            .spawn(move || {
                loop {
                    let (Some(shared), Some(signal)) =
                        (shared_weak.upgrade(), signal_weak.upgrade())
                    else {
                        break;
                    };
                    if signal.stop.load(Ordering::Acquire) {
                        shared.watchdog_running.store(false, Ordering::Release);
                        break;
                    }

                    if let Ok(mu_guard) = signal.mu.lock() {
                        let _ = signal.cv.wait_timeout(mu_guard, check_interval);
                    }
                    if signal.stop.load(Ordering::Acquire) {
                        shared.watchdog_running.store(false, Ordering::Release);
                        break;
                    }

                    if let Ok(mut eng_guard) = shared.engine.try_lock() {
                        match eng_guard.as_ref() {
                            None => {
                                shared.watchdog_running.store(false, Ordering::Release);
                                break;
                            }
                            Some(eng) if eng.last_used.elapsed() >= shared.idle_timeout => {
                                *eng_guard = None;
                                shared.loaded.store(false, Ordering::Release);
                                shared.vram_bytes.store(0, Ordering::Release);
                                if let Ok(mut last) = shared.last_used_snapshot.lock() {
                                    *last = None;
                                }
                                if let Ok(mut s) = shared.last_summary.lock() {
                                    *s = format!(
                                        "auto-unloaded after {}s idle (VRAM freed)",
                                        shared.idle_timeout.as_secs()
                                    );
                                }
                                log::info!(
                                    "[birefnet-cuda] Idle watchdog evicted VRAM arena after {:?}",
                                    shared.idle_timeout
                                );
                                eprintln!(
                                    "[birefnet-cuda] Idle watchdog evicted VRAM arena after {:?}",
                                    shared.idle_timeout
                                );
                                shared.watchdog_running.store(false, Ordering::Release);
                                break;
                            }
                            Some(_) => {}
                        }
                    };
                }
            });

        if spawned.is_err() {
            self.shared.watchdog_running.store(false, Ordering::Release);
        }
    }

    /// Lazily allocate the static VRAM arena (~1.95 GiB) and upload `weights_fp16.bin`.
    pub fn ensure_loaded(&self, plan_path: &Path, weights_path: &Path) -> Result<()> {
        #[cfg(not(feature = "birefnet-cuda"))]
        {
            let _ = (plan_path, weights_path);
            Err(anyhow!(
                "birefnet-cuda feature is disabled in this build; switch engine to ISNet-Anime (WGPU)"
            ))
        }

        #[cfg(feature = "birefnet-cuda")]
        {
            let resolved = if plan_path.as_os_str().is_empty()
                || weights_path.as_os_str().is_empty()
            {
                let hint = if !weights_path.as_os_str().is_empty() {
                    Some(weights_path)
                } else if !plan_path.as_os_str().is_empty() {
                    Some(plan_path)
                } else {
                    None
                };
                detect_birefnet_artifacts(hint).ok_or_else(|| {
                    anyhow!(
                        "BiRefNet-ToonOut artifacts ({BIREFNET_PLAN_FILENAME} + {BIREFNET_WEIGHTS_FILENAME}) not found"
                    )
                })?
            } else {
                BirefNetArtifacts {
                    plan_path: plan_path.to_path_buf(),
                    weights_path: weights_path.to_path_buf(),
                }
            };

            let mut guard = self
                .shared
                .engine
                .lock()
                .map_err(|_| anyhow!("BiRefNet engine mutex poisoned"))?;

            if let Some(eng) = guard.as_mut() {
                if eng.plan_path == resolved.plan_path && eng.weights_path == resolved.weights_path
                {
                    let now = Instant::now();
                    eng.last_used = now;
                    if let Ok(mut snap) = self.shared.last_used_snapshot.lock() {
                        *snap = Some(now);
                    }
                    return Ok(());
                }
                *guard = None;
                self.mark_unloaded_unlocked("reloading...");
            }

            ensure!(
                resolved.plan_path.is_file(),
                "BiRefNet graph plan not found: {}",
                resolved.plan_path.display()
            );
            ensure!(
                resolved.weights_path.is_file(),
                "BiRefNet FP16 weights not found: {}",
                resolved.weights_path.display()
            );

            let t0 = Instant::now();
            let ctx = CudaContext::new(0)
                .context("CUDA device 0 unavailable for BiRefNet-ToonOut (use ISNet-Anime WGPU fallback)")?;
            unsafe { ctx.disable_event_tracking() };
            let stream = ctx.default_stream();
            let plan = GraphPlan::from_file(&resolved.plan_path).with_context(|| {
                format!(
                    "failed to load graph_plan.json from {}",
                    resolved.plan_path.display()
                )
            })?;
            let batch_plan = plan.batch_plan(1)?.clone();
            let arena = StaticArena::from_plan(ctx, stream, &plan, &resolved.weights_path, 1)
                .context("failed to allocate BiRefNet static VRAM arena and upload weights")?;
            let executor =
                GraphExecutor::with_precision(arena, &batch_plan, ComputePrecision::F16Accum)
                    .context("failed to compile BiRefNet GraphExecutor")?;

            let vram_bytes = executor.total_vram_bytes();
            let vram_gib = vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let now = Instant::now();

            let diags = vec![
                format!(
                    "BiRefNet-ToonOut CUDA AOT: {} nodes, Static Arena + FP16 weights = {vram_gib:.2} GiB",
                    executor.num_nodes()
                ),
                format!("Plan: {}", resolved.plan_path.display()),
                format!("Weights: {}", resolved.weights_path.display()),
                format!(
                    "Lazy load time: {elapsed_ms:.1} ms | Idle watchdog: {:.1}s",
                    self.shared.idle_timeout.as_secs_f64()
                ),
            ];
            let summary = format!(
                "BiRefNet-ToonOut CUDA AOT (FP16 1024×1024 | ~{vram_gib:.2} GB VRAM | loaded in {elapsed_ms:.0}ms)"
            );
            log::info!("[birefnet-cuda] {}", diags.join(" | "));
            eprintln!("[birefnet-cuda] {}", diags.join(" | "));

            *guard = Some(BirefNetEngine {
                executor,
                plan_path: resolved.plan_path,
                weights_path: resolved.weights_path,
                last_used: now,
                resizer: Resizer::new(),
            });

            self.shared.vram_bytes.store(vram_bytes, Ordering::Release);
            self.shared.loaded.store(true, Ordering::Release);
            if let Ok(mut snap) = self.shared.last_used_snapshot.lock() {
                *snap = Some(now);
            }
            if let Ok(mut s) = self.shared.last_summary.lock() {
                *s = summary;
            }
            if let Ok(mut d) = self.shared.last_diagnostics.lock() {
                *d = diags;
            }

            drop(guard);
            self.spawn_watchdog_if_needed();
            Ok(())
        }
    }

    /// Run inference on an already-resized and ImageNet-normalized `[1, 3, 1024, 1024]` FP16 tensor,
    /// returning a `1024×1024` `[0.0, 1.0]` probability mask.
    #[cfg(feature = "birefnet-cuda")]
    pub fn infer_nchw_f16(
        &self,
        plan_path: &Path,
        weights_path: &Path,
        nchw_f16: &[f16],
    ) -> Result<Vec<f32>> {
        let expected = 3 * (BIREFNET_INPUT_SIDE as usize) * (BIREFNET_INPUT_SIDE as usize);
        ensure!(
            nchw_f16.len() == expected,
            "BiRefNet NCHW f16 input length mismatch: got {}, expected {expected}",
            nchw_f16.len()
        );

        self.ensure_loaded(plan_path, weights_path)?;
        let mut guard = self
            .shared
            .engine
            .lock()
            .map_err(|_| anyhow!("BiRefNet engine mutex poisoned"))?;
        let eng = guard
            .as_mut()
            .ok_or_else(|| anyhow!("BiRefNet engine unexpectedly unloaded"))?;

        let t0 = Instant::now();
        eng.executor
            .arena_mut()
            .upload_f16("image", nchw_f16)
            .context("upload BiRefNet input tensor")?;
        let out_id = eng
            .executor
            .run_until(None)
            .context("BiRefNet CUDA graph execution failed")?;
        let gpu_mask = eng
            .executor
            .arena()
            .download_f16_by_id(out_id)
            .context("download BiRefNet output mask")?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let now = Instant::now();
        eng.last_used = now;
        if let Ok(mut snap) = self.shared.last_used_snapshot.lock() {
            *snap = Some(now);
        }
        log::debug!("[birefnet-cuda] frame inferred in {elapsed_ms:.1} ms");

        let mut out = Vec::with_capacity(gpu_mask.len());
        for v in gpu_mask {
            let f = v.to_f32();
            out.push(if f.is_finite() {
                f.clamp(0.0, 1.0)
            } else {
                0.0
            });
        }
        Ok(out)
    }

    /// Run single-frame segmentation on RGBA (`src_w × src_h`) and return a raw `[0.0, 1.0]`
    /// probability mask upscaled/resized to `(src_w, src_h)` for instant live preview sliders.
    pub fn infer_single_frame_raw_mask(
        &self,
        plan_path: &Path,
        weights_path: &Path,
        rgba: &[u8],
        src_w: u32,
        src_h: u32,
    ) -> Result<Vec<f32>> {
        #[cfg(not(feature = "birefnet-cuda"))]
        {
            let _ = (plan_path, weights_path, rgba, src_w, src_h);
            Err(anyhow!(
                "birefnet-cuda feature is disabled in this build; use ISNet-Anime (WGPU)"
            ))
        }

        #[cfg(feature = "birefnet-cuda")]
        {
            let mut local_resizer = Resizer::new();
            let mut nchw_f16 = Vec::new();
            preprocess_rgba_to_birefnet_nchw_f16(
                &mut local_resizer,
                rgba,
                src_w,
                src_h,
                &mut nchw_f16,
            )?;

            let mask_1024 = self.infer_nchw_f16(plan_path, weights_path, &nchw_f16)?;

            let mut guard = self
                .shared
                .engine
                .lock()
                .map_err(|_| anyhow!("BiRefNet engine mutex poisoned"))?;
            if let Some(eng) = guard.as_mut() {
                let res = resize_mask_f32(
                    &mut eng.resizer,
                    &mask_1024,
                    BIREFNET_INPUT_SIDE,
                    BIREFNET_INPUT_SIDE,
                    src_w,
                    src_h,
                );
                let now = Instant::now();
                eng.last_used = now;
                if let Ok(mut snap) = self.shared.last_used_snapshot.lock() {
                    *snap = Some(now);
                }
                res
            } else {
                resize_mask_f32(
                    &mut local_resizer,
                    &mask_1024,
                    BIREFNET_INPUT_SIDE,
                    BIREFNET_INPUT_SIDE,
                    src_w,
                    src_h,
                )
            }
        }
    }
}

/// Resize an RGBA frame to `1024×1024` using SIMD bilinear filtering and convert it to
/// ImageNet-normalized FP16 NCHW (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).
#[cfg(feature = "birefnet-cuda")]
pub fn preprocess_rgba_to_birefnet_nchw_f16(
    resizer: &mut Resizer,
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    out_f16: &mut Vec<f16>,
) -> Result<()> {
    let side = BIREFNET_INPUT_SIDE;
    let plane = (side as usize) * (side as usize);
    out_f16.resize(3 * plane, f16::ZERO);

    let rgba_1024_owned;
    let rgba_1024: &[u8] = if src_w == side && src_h == side {
        ensure!(
            rgba.len() >= plane * 4,
            "RGBA buffer shorter than {}x{}x4",
            side,
            side
        );
        &rgba[..plane * 4]
    } else {
        let src_view = ImageRef::new(src_w, src_h, rgba, PixelType::U8x4)
            .context("invalid RGBA buffer for BiRefNet resize")?;
        let mut dst_img = Image::new(side, side, PixelType::U8x4);
        resizer
            .resize(
                &src_view,
                &mut dst_img,
                &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear)),
            )
            .context("fast_image_resize failed for BiRefNet 1024x1024")?;
        rgba_1024_owned = dst_img.into_vec();
        &rgba_1024_owned
    };

    write_imagenet_nchw_f16(rgba_1024, side, side, out_f16);
    Ok(())
}

/// Write ImageNet-normalized (`mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`)
/// FP16 NCHW tensor from RGBA8 pixels.
#[cfg(feature = "birefnet-cuda")]
pub fn write_imagenet_nchw_f16(rgba: &[u8], w: u32, h: u32, out: &mut [f16]) {
    let plane = (w as usize) * (h as usize);
    debug_assert_eq!(out.len(), 3 * plane);

    const INV_255: f32 = 1.0 / 255.0;
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const INV_STD: [f32; 3] = [1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225];

    let (r_plane, rest) = out.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);

    for idx in 0..plane {
        let off = idx * 4;
        r_plane[idx] = f16::from_f32((rgba[off] as f32 * INV_255 - MEAN[0]) * INV_STD[0]);
        g_plane[idx] = f16::from_f32((rgba[off + 1] as f32 * INV_255 - MEAN[1]) * INV_STD[1]);
        b_plane[idx] = f16::from_f32((rgba[off + 2] as f32 * INV_255 - MEAN[2]) * INV_STD[2]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_labels_match_ui_spec() {
        assert_eq!(
            SegmentationEngine::BiRefNetCuda.label(),
            "BiRefNet-ToonOut (CUDA AOT)"
        );
        assert_eq!(
            SegmentationEngine::IsNetAnimeWgpu.label(),
            "ISNet-Anime (WGPU — Universal)"
        );
    }

    #[cfg(feature = "birefnet-cuda")]
    #[test]
    fn imagenet_f16_normalization_matches_reference() {
        let rgba = [255u8, 128, 0, 255, 0, 255, 64, 128];
        let mut out = vec![f16::ZERO; 6];
        write_imagenet_nchw_f16(&rgba, 2, 1, &mut out);

        let exp_r0 = (1.0 - 0.485) / 0.229;
        let exp_r1 = (0.0 - 0.485) / 0.229;
        let exp_g0 = (128.0 / 255.0 - 0.456) / 0.224;
        let exp_b1 = (64.0 / 255.0 - 0.406) / 0.225;

        assert!((out[0].to_f32() - exp_r0).abs() < 5e-3);
        assert!((out[1].to_f32() - exp_r1).abs() < 5e-3);
        assert!((out[2].to_f32() - exp_g0).abs() < 5e-3);
        assert!((out[5].to_f32() - exp_b1).abs() < 5e-3);
    }

    #[test]
    fn manager_starts_unloaded_with_zero_vram() {
        let mgr = BirefNetManager::new();
        assert!(!mgr.is_loaded());
        assert_eq!(mgr.vram_bytes(), 0);
        assert_eq!(mgr.idle_remaining_secs(), None);
        assert_eq!(mgr.idle_timeout(), DEFAULT_BIREFNET_IDLE_TIMEOUT);
        mgr.unload();
        assert!(!mgr.is_loaded());
    }

    #[test]
    fn resolve_birefnet_artifacts_supports_dir_and_either_file() {
        let dir = std::env::temp_dir().join(format!("anima-birefnet-art-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let plan = dir.join(BIREFNET_PLAN_FILENAME);
        let weights = dir.join(BIREFNET_WEIGHTS_FILENAME);
        std::fs::write(&plan, b"{}").unwrap();
        std::fs::write(&weights, b"weights").unwrap();

        let from_dir = resolve_birefnet_artifacts_from(&dir).expect("from dir");
        assert_eq!(from_dir.plan_path, plan);
        assert_eq!(from_dir.weights_path, weights);

        let from_weights = resolve_birefnet_artifacts_from(&weights).expect("from weights");
        assert_eq!(from_weights.plan_path, plan);
        assert_eq!(from_weights.weights_path, weights);

        let from_plan = resolve_birefnet_artifacts_from(&plan).expect("from plan");
        assert_eq!(from_plan.plan_path, plan);
        assert_eq!(from_plan.weights_path, weights);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(not(feature = "birefnet-cuda"))]
    #[test]
    fn watchdog_evicts_stub_engine_after_idle_timeout() {
        let mgr = BirefNetManager::with_idle_timeout(Duration::from_millis(80));
        {
            let arc = mgr.engine_arc();
            let mut g = arc.lock().unwrap();
            *g = Some(BirefNetEngine {
                last_used: Instant::now() - Duration::from_millis(120),
            });
            mgr.shared.loaded.store(true, Ordering::Release);
            mgr.shared.vram_bytes.store(2_000_000_000, Ordering::Release);
        }
        mgr.spawn_watchdog_if_needed();
        std::thread::sleep(Duration::from_millis(200));
        assert!(!mgr.is_loaded());
        assert_eq!(mgr.vram_bytes(), 0);
        assert!(mgr.engine_arc().lock().unwrap().is_none());
    }
}
