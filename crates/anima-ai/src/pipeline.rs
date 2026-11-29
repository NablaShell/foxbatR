//! Zero-disk 3-thread streaming pipeline (`Decoder -> Inference -> Postprocess & Encode`)
//! connected by `crossbeam_channel::bounded(3)` backpressure queues,
//! Animated WebP (`webp-animation`) encoder, and WebM VP9 (`yuva420p`) encoder.

use std::io::{BufReader, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use crossbeam_channel::{self, Receiver, Sender};
use fast_image_resize::Resizer;
use image::AnimationDecoder;
use serde::{Deserialize, Serialize};
use webp_animation::prelude::*;

#[cfg(feature = "birefnet-cuda")]
use crate::birefnet::preprocess_rgba_to_birefnet_nchw_f16;
use crate::birefnet::{BirefNetManager, SegmentationEngine};
use crate::inference::{resize_mask_f32, AiSessionManager, InferenceResolution, ModelKind};
use crate::postprocess::{
    apply_mask_and_decontaminate, trim_transparent_frames, CropRect, MattingParams, ProcessedFrame,
    TemporalMaskEma,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum OutputFormat {
    #[default]
    AnimatedWebP,
    WebmVp9,
}

impl OutputFormat {
    pub fn extension(self) -> &'static str {
        match self {
            Self::AnimatedWebP => "webp",
            Self::WebmVp9 => "webm",
        }
    }
}

#[derive(Debug, Clone)]
pub struct MattingConfig {
    pub input_path: PathBuf,
    pub engine: SegmentationEngine,
    pub model_path: PathBuf,
    pub birefnet_plan_path: PathBuf,
    pub birefnet_weights_path: PathBuf,
    pub model_kind: ModelKind,
    pub resolution: InferenceResolution,
    pub batch_size: usize,
    pub output_format: OutputFormat,
    pub params: MattingParams,
    pub auto_crop: bool,
    pub webp_quality: f32,
}

impl Default for MattingConfig {
    fn default() -> Self {
        Self {
            input_path: PathBuf::new(),
            engine: SegmentationEngine::IsNetAnimeWgpu,
            model_path: PathBuf::new(),
            birefnet_plan_path: PathBuf::new(),
            birefnet_weights_path: PathBuf::new(),
            model_kind: ModelKind::IsNetAnime,
            resolution: InferenceResolution::Detailed1024,
            batch_size: 4,
            output_format: OutputFormat::AnimatedWebP,
            params: MattingParams::default(),
            auto_crop: true,
            webp_quality: 88.0,
        }
    }
}

/// Decoded single frame + total-frame estimate for instant live-preview scrubbing.
#[derive(Debug, Clone)]
pub struct PreviewFrameDecode {
    pub frame: ProcessedFrame,
    pub total_frames: Option<usize>,
    pub clamped_index: usize,
}

#[derive(Debug, Clone)]
pub struct EncodedAsset {
    pub format: OutputFormat,
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub frame_count: usize,
    pub delays_ms: Vec<u32>,
}

#[derive(Debug, Clone)]
pub enum MattingProgress {
    Started {
        total_hint: Option<usize>,
    },
    FrameProgress {
        frames_done: usize,
        total_hint: Option<usize>,
        fps: f64,
        eta_secs: Option<f64>,
    },
    PreviewFrame {
        frame_index: usize,
        total_hint: Option<usize>,
        w: u32,
        h: u32,
        rgba: Arc<[u8]>,
        fps: f64,
        eta_secs: Option<f64>,
    },
    Encoding {
        frames_done: usize,
        format: OutputFormat,
    },
    Finished(EncodedAsset),
    Cancelled,
    Failed(String),
}

struct DecodedInputFrame {
    index: usize,
    w: u32,
    h: u32,
    rgba: Vec<u8>,
    #[cfg(feature = "birefnet-cuda")]
    birefnet_nchw_f16: Option<Vec<half::f16>>,
    delay_ms: u32,
    total_hint: Option<usize>,
}

struct InferredMaskFrame {
    index: usize,
    w: u32,
    h: u32,
    rgba: Vec<u8>,
    delay_ms: u32,
    mask: Vec<f32>,
    mask_w: u32,
    mask_h: u32,
    total_hint: Option<usize>,
}

/// Spawn the zero-disk 3-thread background-removal pipeline on background threads
/// using the Burn `AiSessionManager` (ISNet-Anime WGPU/CUDA).
pub fn start_matting_job(
    cfg: MattingConfig,
    session_mgr: Arc<std::sync::Mutex<AiSessionManager>>,
    cancel_token: Arc<AtomicBool>,
) -> mpsc::Receiver<MattingProgress> {
    start_matting_job_with_birefnet(cfg, session_mgr, BirefNetManager::new(), cancel_token)
}

/// Spawn the zero-disk 3-thread background-removal pipeline with both
/// `AiSessionManager` (ISNet-Anime) and `BirefNetManager` (BiRefNet-ToonOut CUDA AOT).
pub fn start_matting_job_with_birefnet(
    cfg: MattingConfig,
    session_mgr: Arc<std::sync::Mutex<AiSessionManager>>,
    birefnet_mgr: BirefNetManager,
    cancel_token: Arc<AtomicBool>,
) -> mpsc::Receiver<MattingProgress> {
    let (prog_tx, prog_rx) = mpsc::channel();
    std::thread::Builder::new()
        .name("anima-ai-coordinator".to_string())
        .spawn(move || {
            let res = run_matting_pipeline_with_birefnet(
                cfg,
                session_mgr,
                birefnet_mgr,
                cancel_token.clone(),
                &prog_tx,
            );
            match res {
                Ok(asset) => {
                    let _ = prog_tx.send(MattingProgress::Finished(asset));
                }
                Err(err) => {
                    if cancel_token.load(Ordering::Relaxed) {
                        let _ = prog_tx.send(MattingProgress::Cancelled);
                    } else {
                        let _ = prog_tx.send(MattingProgress::Failed(format!("{err:#}")));
                    }
                }
            }
        })
        .ok();
    prog_rx
}

/// Run the 3-thread `crossbeam_channel::bounded(3)` streaming pipeline synchronously.
pub fn run_matting_pipeline(
    cfg: MattingConfig,
    session_mgr: Arc<std::sync::Mutex<AiSessionManager>>,
    cancel_token: Arc<AtomicBool>,
    prog_tx: &mpsc::Sender<MattingProgress>,
) -> Result<EncodedAsset> {
    run_matting_pipeline_with_birefnet(
        cfg,
        session_mgr,
        BirefNetManager::new(),
        cancel_token,
        prog_tx,
    )
}

/// Run the 3-thread `crossbeam_channel::bounded(3)` streaming pipeline synchronously
/// with a shared [`BirefNetManager`].
pub fn run_matting_pipeline_with_birefnet(
    cfg: MattingConfig,
    session_mgr: Arc<std::sync::Mutex<AiSessionManager>>,
    birefnet_mgr: BirefNetManager,
    cancel_token: Arc<AtomicBool>,
    prog_tx: &mpsc::Sender<MattingProgress>,
) -> Result<EncodedAsset> {
    // Bounded(3) channels provide strict backpressure so RAM never balloons on long animations.
    let (tx_decode, rx_decode) = crossbeam_channel::bounded::<Result<DecodedInputFrame>>(3);
    let (tx_infer, rx_infer) = crossbeam_channel::bounded::<Result<InferredMaskFrame>>(3);

    let input_path = cfg.input_path.clone();
    let engine = cfg.engine;
    let cancel_dec = Arc::clone(&cancel_token);
    let t_decode = std::thread::Builder::new()
        .name("anima-ai-decode".to_string())
        .spawn(move || {
            let preprocess_birefnet = engine == SegmentationEngine::BiRefNetCuda;
            if let Err(err) =
                decode_media_stream(&input_path, preprocess_birefnet, &cancel_dec, &tx_decode)
            {
                let _ = tx_decode.send(Err(err));
            }
        })
        .context("spawn decoder thread")?;

    let model_path = cfg.model_path.clone();
    let birefnet_plan_path = cfg.birefnet_plan_path.clone();
    let birefnet_weights_path = cfg.birefnet_weights_path.clone();
    let model_kind = cfg.model_kind;
    let resolution = cfg.resolution;
    let batch_size = cfg.batch_size.clamp(1, 8);
    let cancel_inf = Arc::clone(&cancel_token);
    let prog_tx_inf = prog_tx.clone();
    let t_infer = std::thread::Builder::new()
        .name("anima-ai-infer".to_string())
        .spawn(move || {
            let res = match engine {
                SegmentationEngine::BiRefNetCuda => run_birefnet_infer_worker(
                    &birefnet_mgr,
                    &birefnet_plan_path,
                    &birefnet_weights_path,
                    &rx_decode,
                    &tx_infer,
                    &cancel_inf,
                    &prog_tx_inf,
                ),
                SegmentationEngine::IsNetAnimeWgpu => run_isnet_infer_worker(
                    &session_mgr,
                    &model_path,
                    model_kind,
                    resolution,
                    batch_size,
                    &rx_decode,
                    &tx_infer,
                    &cancel_inf,
                    &prog_tx_inf,
                ),
            };
            if let Err(err) = res {
                let _ = tx_infer.send(Err(err));
            }
        })
        .context("spawn inference thread")?;

    // Thread 3 (Postprocess + Streaming Preview + Encode) runs on coordinator thread.
    let mut resizer = Resizer::new();
    let mut temporal_ema = TemporalMaskEma::default();
    let mut processed: Vec<ProcessedFrame> = Vec::new();
    let mut started_sent = false;
    let mut t_stream_start: Option<Instant> = None;
    let mut last_preview_sent = Instant::now() - Duration::from_secs(10);

    loop {
        if cancel_token.load(Ordering::Relaxed) {
            drop(rx_infer);
            let _ = t_decode.join();
            let _ = t_infer.join();
            return Err(anyhow!("cancelled"));
        }
        let item = match rx_infer.recv() {
            Ok(item) => item,
            Err(_) => break,
        };
        let inf = item?;
        let start_time = *t_stream_start.get_or_insert_with(Instant::now);
        if !started_sent {
            let _ = prog_tx.send(MattingProgress::Started {
                total_hint: inf.total_hint,
            });
            started_sent = true;
        }
        let mut full_mask = resize_mask_f32(
            &mut resizer,
            &inf.mask,
            inf.mask_w,
            inf.mask_h,
            inf.w,
            inf.h,
        )?;
        temporal_ema.apply(&mut full_mask, inf.w, inf.h, cfg.params.temporal_ema);
        let mut rgba = inf.rgba;
        apply_mask_and_decontaminate(
            &mut rgba,
            &full_mask,
            inf.w as usize,
            inf.h as usize,
            &cfg.params,
        );

        let frames_done = inf.index + 1;
        let elapsed_s = start_time.elapsed().as_secs_f64().max(1e-3);
        let fps = frames_done as f64 / elapsed_s;
        let eta_secs = inf.total_hint.map(|total| {
            let rem = total.saturating_sub(frames_done);
            if rem == 0 {
                0.0
            } else {
                rem as f64 / fps.max(1e-6)
            }
        });

        let _ = prog_tx.send(MattingProgress::FrameProgress {
            frames_done,
            total_hint: inf.total_hint,
            fps,
            eta_secs,
        });

        if inf.index == 0 || last_preview_sent.elapsed() >= Duration::from_millis(250) {
            let _ = prog_tx.send(MattingProgress::PreviewFrame {
                frame_index: inf.index,
                total_hint: inf.total_hint,
                w: inf.w,
                h: inf.h,
                rgba: Arc::from(rgba.as_slice()),
                fps,
                eta_secs,
            });
            last_preview_sent = Instant::now();
        }

        processed.push(ProcessedFrame {
            w: inf.w,
            h: inf.h,
            rgba,
            delay_ms: inf.delay_ms,
        });
    }

    let _ = t_decode.join();
    let _ = t_infer.join();

    if cancel_token.load(Ordering::Relaxed) {
        return Err(anyhow!("cancelled"));
    }
    if processed.is_empty() {
        return Err(anyhow!(
            "no frames decoded from {}",
            cfg.input_path.display()
        ));
    }

    if cfg.auto_crop {
        let even = cfg.output_format == OutputFormat::WebmVp9;
        let _ = trim_transparent_frames(&mut processed, 8, 4, even);
    }

    if let Some(last) = processed.last() {
        let elapsed_s = t_stream_start
            .map(|t| t.elapsed().as_secs_f64().max(1e-3))
            .unwrap_or(1.0);
        let fps = processed.len() as f64 / elapsed_s;
        let _ = prog_tx.send(MattingProgress::PreviewFrame {
            frame_index: processed.len().saturating_sub(1),
            total_hint: Some(processed.len()),
            w: last.w,
            h: last.h,
            rgba: Arc::from(last.rgba.as_slice()),
            fps,
            eta_secs: Some(0.0),
        });
    }

    let _ = prog_tx.send(MattingProgress::Encoding {
        frames_done: processed.len(),
        format: cfg.output_format,
    });

    let w = processed[0].w;
    let h = processed[0].h;
    let delays_ms: Vec<u32> = processed.iter().map(|f| f.delay_ms).collect();
    let bytes = match cfg.output_format {
        OutputFormat::AnimatedWebP => encode_animated_webp(&processed, cfg.webp_quality)?,
        OutputFormat::WebmVp9 => encode_webm_vp9(&processed)?,
    };

    Ok(EncodedAsset {
        format: cfg.output_format,
        bytes,
        width: w,
        height: h,
        frame_count: processed.len(),
        delays_ms,
    })
}

fn run_birefnet_infer_worker(
    birefnet_mgr: &BirefNetManager,
    plan_path: &Path,
    weights_path: &Path,
    rx_decode: &Receiver<Result<DecodedInputFrame>>,
    tx_infer: &Sender<Result<InferredMaskFrame>>,
    cancel: &AtomicBool,
    prog_tx: &mpsc::Sender<MattingProgress>,
) -> Result<()> {
    #[cfg(not(feature = "birefnet-cuda"))]
    {
        let _ = (
            birefnet_mgr,
            plan_path,
            weights_path,
            rx_decode,
            tx_infer,
            cancel,
            prog_tx,
        );
        Err(anyhow!(
            "birefnet-cuda feature is disabled; select ISNet-Anime (WGPU)"
        ))
    }

    #[cfg(feature = "birefnet-cuda")]
    {
        use crate::birefnet::BIREFNET_INPUT_SIDE;

        birefnet_mgr.ensure_loaded(plan_path, weights_path)?;
        let mut started_sent = false;
        let mut fallback_resizer: Option<Resizer> = None;

        for item in rx_decode {
            if cancel.load(Ordering::Relaxed) {
                return Err(anyhow!("cancelled"));
            }
            let mut frame = item?;
            if !started_sent {
                let _ = prog_tx.send(MattingProgress::Started {
                    total_hint: frame.total_hint,
                });
                started_sent = true;
            }

            let nchw_f16 = match frame.birefnet_nchw_f16.take() {
                Some(buf) => buf,
                None => {
                    let r = fallback_resizer.get_or_insert_with(Resizer::new);
                    let mut buf = Vec::new();
                    preprocess_rgba_to_birefnet_nchw_f16(
                        r,
                        &frame.rgba,
                        frame.w,
                        frame.h,
                        &mut buf,
                    )?;
                    buf
                }
            };

            let mask = birefnet_mgr.infer_nchw_f16(plan_path, weights_path, &nchw_f16)?;
            if tx_infer
                .send(Ok(InferredMaskFrame {
                    index: frame.index,
                    w: frame.w,
                    h: frame.h,
                    rgba: frame.rgba,
                    delay_ms: frame.delay_ms,
                    mask,
                    mask_w: BIREFNET_INPUT_SIDE,
                    mask_h: BIREFNET_INPUT_SIDE,
                    total_hint: frame.total_hint,
                }))
                .is_err()
            {
                return Ok(());
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn run_isnet_infer_worker(
    session_mgr: &Arc<std::sync::Mutex<AiSessionManager>>,
    model_path: &Path,
    model_kind: ModelKind,
    resolution: InferenceResolution,
    batch_size: usize,
    rx_decode: &Receiver<Result<DecodedInputFrame>>,
    tx_infer: &Sender<Result<InferredMaskFrame>>,
    cancel: &AtomicBool,
    prog_tx: &mpsc::Sender<MattingProgress>,
) -> Result<()> {
    let mut mgr = session_mgr
        .lock()
        .map_err(|_| anyhow!("AI session mutex poisoned"))?;
    mgr.ensure_loaded(model_path, model_kind, resolution)?;
    let mut started_sent = false;

    let mut batch = Vec::with_capacity(batch_size);
    for item in rx_decode {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("cancelled"));
        }
        let frame = item?;
        if !started_sent {
            let _ = prog_tx.send(MattingProgress::Started {
                total_hint: frame.total_hint,
            });
            started_sent = true;
        }
        batch.push(frame);
        if batch.len() < batch_size {
            continue;
        }

        let refs: Vec<(&[u8], u32, u32)> = batch
            .iter()
            .map(|f| (f.rgba.as_slice(), f.w, f.h))
            .collect();
        let masks = mgr.infer_mask_batch(&refs, model_kind)?;
        for (frame, (mask, mw, mh)) in batch.drain(..).zip(masks) {
            if tx_infer
                .send(Ok(InferredMaskFrame {
                    index: frame.index,
                    w: frame.w,
                    h: frame.h,
                    rgba: frame.rgba,
                    delay_ms: frame.delay_ms,
                    mask,
                    mask_w: mw,
                    mask_h: mh,
                    total_hint: frame.total_hint,
                }))
                .is_err()
            {
                return Ok(());
            }
        }
    }

    if !batch.is_empty() {
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("cancelled"));
        }
        let refs: Vec<(&[u8], u32, u32)> = batch
            .iter()
            .map(|f| (f.rgba.as_slice(), f.w, f.h))
            .collect();
        let masks = mgr.infer_mask_batch(&refs, model_kind)?;
        for (frame, (mask, mw, mh)) in batch.drain(..).zip(masks) {
            if tx_infer
                .send(Ok(InferredMaskFrame {
                    index: frame.index,
                    w: frame.w,
                    h: frame.h,
                    rgba: frame.rgba,
                    delay_ms: frame.delay_ms,
                    mask,
                    mask_w: mw,
                    mask_h: mh,
                    total_hint: frame.total_hint,
                }))
                .is_err()
            {
                return Ok(());
            }
        }
    }
    Ok(())
}

/// Decode a single preview frame at `frame_index` (fast seek for video, indexed for GIF/WebP/APNG).
pub fn decode_media_frame_at(path: &Path, frame_index: usize) -> Result<PreviewFrameDecode> {
    let ext = media_extension(path);
    if is_video_extension(&ext) {
        return decode_video_single_frame(path, frame_index);
    }
    let mut frames = decode_image_frames(path, &ext)?;
    let total = frames.len();
    if total == 0 {
        return Err(anyhow!("no frames decoded from {}", path.display()));
    }
    let idx = frame_index.min(total - 1);
    let frame = frames.swap_remove(idx);
    Ok(PreviewFrameDecode {
        frame,
        total_frames: Some(total),
        clamped_index: idx,
    })
}

/// Decode still images, GIF/APNG/WebP animations, or video frames (up to `max_frames`)
/// using the zero-disk streaming decoder.
pub fn decode_media_frames(path: &Path, max_frames: usize) -> Result<Vec<ProcessedFrame>> {
    let limit = max_frames.max(1);
    let (tx, rx) = crossbeam_channel::bounded::<Result<DecodedInputFrame>>(3);
    let cancel = Arc::new(AtomicBool::new(false));
    let path_owned = path.to_path_buf();
    let cancel_worker = Arc::clone(&cancel);
    let handle = std::thread::Builder::new()
        .name("anima-ai-preview-decode".to_string())
        .spawn(move || {
            if let Err(err) = decode_media_stream(&path_owned, false, &cancel_worker, &tx) {
                let _ = tx.send(Err(err));
            }
        })
        .context("spawn preview decoder thread")?;

    let mut out = Vec::new();
    for item in rx {
        let frame = item?;
        out.push(ProcessedFrame {
            w: frame.w,
            h: frame.h,
            rgba: frame.rgba,
            delay_ms: frame.delay_ms,
        });
        if out.len() >= limit {
            cancel.store(true, Ordering::Relaxed);
            break;
        }
    }
    let _ = handle.join();
    if out.is_empty() {
        return Err(anyhow!("no frames decoded from {}", path.display()));
    }
    Ok(out)
}

/// Auto-crop an already-transparent image, animation, or video uniformly across frames
/// without AI inference and encode to Animated WebP or WebM VP9.
pub fn auto_crop_media_to_asset(
    path: &Path,
    format: OutputFormat,
    alpha_threshold: u8,
    pad_px: u32,
    webp_quality: f32,
) -> Result<(EncodedAsset, Option<CropRect>)> {
    let mut frames = decode_media_frames(path, usize::MAX)?;
    let even = format == OutputFormat::WebmVp9;
    let crop = trim_transparent_frames(&mut frames, alpha_threshold, pad_px, even);
    let delays_ms: Vec<u32> = frames.iter().map(|f| f.delay_ms).collect();
    let bytes = match format {
        OutputFormat::AnimatedWebP => encode_animated_webp(&frames, webp_quality)?,
        OutputFormat::WebmVp9 => encode_webm_vp9(&frames)?,
    };
    let asset = EncodedAsset {
        format,
        bytes,
        width: frames[0].w,
        height: frames[0].h,
        frame_count: frames.len(),
        delays_ms,
    };
    Ok((asset, crop))
}

/// Decode WebP (static or animated) bytes cleanly using `libwebp`, preserving transparent borders.
///
/// Bounds are enforced for untrusted media: input size, frame dimensions,
/// frame count and total decoded pixel memory.
pub fn decode_webp_bytes(bytes: &[u8]) -> Result<Vec<ProcessedFrame>> {
    const MAX_INPUT_BYTES: usize = 256 * 1024 * 1024;
    const MAX_FRAMES: usize = 4096;
    const MAX_SIDE: u32 = 8192;
    const MAX_DECODED_BYTES: u64 = 512 * 1024 * 1024;

    if bytes.len() > MAX_INPUT_BYTES {
        return Err(anyhow!(
            "WebP input is too large ({} bytes, limit {MAX_INPUT_BYTES})",
            bytes.len()
        ));
    }

    if let Ok(dec) = Decoder::new(bytes) {
        let mut decoded = Vec::new();
        let mut total = 0u64;
        let mut prev_ts = 0i32;
        for f in dec {
            let (w, h) = f.dimensions();
            if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE {
                return Err(anyhow!("unsupported WebP frame dimensions {w}x{h}"));
            }
            if decoded.len() >= MAX_FRAMES {
                return Err(anyhow!("WebP has more than {MAX_FRAMES} frames"));
            }
            let data = f.data();
            let expected = (w as u64)
                .checked_mul(h as u64)
                .and_then(|v| v.checked_mul(4))
                .context("WebP frame size overflow")?;
            if data.len() as u64 != expected {
                return Err(anyhow!(
                    "WebP frame buffer has {} bytes, expected {expected}",
                    data.len()
                ));
            }
            total = total
                .checked_add(expected)
                .context("WebP decoded size overflow")?;
            if total > MAX_DECODED_BYTES {
                return Err(anyhow!(
                    "WebP decoded frames exceed the {MAX_DECODED_BYTES}-byte limit"
                ));
            }
            let ts = f.timestamp();
            let delta = ts - prev_ts;
            let delay = if delta <= 0 {
                100
            } else {
                (delta as u32).max(10)
            };
            prev_ts = ts;
            decoded.push(ProcessedFrame {
                w,
                h,
                rgba: data.to_vec(),
                delay_ms: delay,
            });
        }
        if !decoded.is_empty() {
            return Ok(decoded);
        }
    }

    let mut reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .context("cannot inspect WebP image")?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(MAX_DECODED_BYTES);
    reader.limits(limits);
    let rgba = reader
        .decode()
        .context("cannot decode WebP image")?
        .to_rgba8();
    let frame = ProcessedFrame {
        w: rgba.width(),
        h: rgba.height(),
        rgba: rgba.into_raw(),
        delay_ms: 33,
    };
    if frame.w == 0 || frame.h == 0 || frame.w > MAX_SIDE || frame.h > MAX_SIDE {
        return Err(anyhow!(
            "unsupported WebP frame dimensions {}x{}",
            frame.w,
            frame.h
        ));
    }
    Ok(vec![frame])
}

/// Encode processed RGBA frames into an Animated WebP container with full 8-bit alpha.
pub fn encode_animated_webp(frames: &[ProcessedFrame], quality: f32) -> Result<Vec<u8>> {
    let first = frames
        .first()
        .ok_or_else(|| anyhow!("no frames to encode"))?;
    let mut encoder = Encoder::new_with_options(
        (first.w, first.h),
        EncoderOptions {
            kmin: 3,
            kmax: 5,
            encoding_config: Some(EncodingConfig {
                quality: quality.clamp(1.0, 100.0),
                encoding_type: EncodingType::Lossy(LossyEncodingConfig {
                    alpha_compression: true,
                    alpha_quality: 95,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        },
    )
    .map_err(|e| anyhow!("webp encoder init failed: {e}"))?;

    let mut ts_ms: i32 = 0;
    for f in frames {
        if f.w != first.w || f.h != first.h {
            return Err(anyhow!("inconsistent frame dimensions in WebP encoder"));
        }
        encoder
            .add_frame(&f.rgba, ts_ms)
            .map_err(|e| anyhow!("webp add_frame failed: {e}"))?;
        ts_ms = ts_ms.saturating_add(f.delay_ms.max(10) as i32);
    }

    let webp_data = encoder
        .finalize(ts_ms.max(10))
        .map_err(|e| anyhow!("webp finalize failed: {e}"))?;
    Ok(webp_data.to_vec())
}

/// Encode processed RGBA frames to WebM (`libvpx-vp9`, `pix_fmt = yuva420p`) via `ffmpeg` stdin pipe.
pub fn encode_webm_vp9(frames: &[ProcessedFrame]) -> Result<Vec<u8>> {
    let first = frames
        .first()
        .ok_or_else(|| anyhow!("no frames to encode"))?;
    let avg_delay =
        (frames.iter().map(|f| f.delay_ms as f64).sum::<f64>() / frames.len() as f64).max(10.0);
    let fps = (1000.0 / avg_delay).clamp(1.0, 120.0);

    // Ensure even dimensions required by yuva420p.
    let w = (first.w & !1).max(2);
    let h = (first.h & !1).max(2);

    let temp_out = std::env::temp_dir().join(format!("anima-ai-vp9-{}.webm", std::process::id()));
    let mut child = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            &format!("{w}x{h}"),
            "-framerate",
            &format!("{fps:.3}"),
            "-i",
            "pipe:0",
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuva420p",
            "-b:v",
            "0",
            "-crf",
            "30",
            "-auto-alt-ref",
            "0",
        ])
        .arg(&temp_out)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn ffmpeg for WebM VP9 encoding")?;

    {
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("ffmpeg stdin missing"))?;
        for f in frames {
            if f.w == w && f.h == h {
                stdin.write_all(&f.rgba)?;
            } else {
                let mut padded = vec![0u8; (w * h * 4) as usize];
                let copy_w = f.w.min(w) as usize * 4;
                for row in 0..f.h.min(h) as usize {
                    let s0 = row * f.w as usize * 4;
                    let d0 = row * w as usize * 4;
                    padded[d0..d0 + copy_w].copy_from_slice(&f.rgba[s0..s0 + copy_w]);
                }
                stdin.write_all(&padded)?;
            }
        }
    }

    let output = child.wait_with_output()?;
    if !output.status.success() {
        let _ = std::fs::remove_file(&temp_out);
        let msg = String::from_utf8_lossy(&output.stderr);
        return Err(anyhow!("ffmpeg VP9 WebM encoding failed: {msg}"));
    }

    let bytes = std::fs::read(&temp_out).context("read encoded WebM")?;
    let _ = std::fs::remove_file(&temp_out);
    Ok(bytes)
}

fn media_extension(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default()
}

fn is_video_extension(ext: &str) -> bool {
    matches!(
        ext,
        "mp4" | "m4v" | "webm" | "mov" | "mkv" | "avi" | "ogv" | "mpg" | "mpeg"
    )
}

fn decode_image_frames(path: &Path, ext: &str) -> Result<Vec<ProcessedFrame>> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if ext == "gif" {
        let dec = image::codecs::gif::GifDecoder::new(Cursor::new(&bytes))?;
        Ok(collect_image_frames(dec.into_frames().collect_frames()?))
    } else if ext == "webp" {
        decode_webp_bytes(&bytes)
    } else if ext == "apng" || ext == "png" {
        let dec = image::codecs::png::PngDecoder::new(Cursor::new(&bytes))?;
        if dec.is_apng()? {
            Ok(collect_image_frames(
                dec.apng()?.into_frames().collect_frames()?,
            ))
        } else {
            let rgba = image::load_from_memory(&bytes)?.to_rgba8();
            Ok(vec![ProcessedFrame {
                w: rgba.width(),
                h: rgba.height(),
                rgba: rgba.into_raw(),
                delay_ms: 33,
            }])
        }
    } else {
        let rgba = image::load_from_memory(&bytes)?.to_rgba8();
        Ok(vec![ProcessedFrame {
            w: rgba.width(),
            h: rgba.height(),
            rgba: rgba.into_raw(),
            delay_ms: 33,
        }])
    }
}

fn send_decoded_frame(
    tx: &Sender<Result<DecodedInputFrame>>,
    resizer: &mut Option<Resizer>,
    preprocess_birefnet: bool,
    index: usize,
    w: u32,
    h: u32,
    rgba: Vec<u8>,
    delay_ms: u32,
    total_hint: Option<usize>,
) -> Result<bool> {
    #[cfg(feature = "birefnet-cuda")]
    let birefnet_nchw_f16 = if preprocess_birefnet {
        let r = resizer.get_or_insert_with(Resizer::new);
        let mut buf = Vec::new();
        preprocess_rgba_to_birefnet_nchw_f16(r, &rgba, w, h, &mut buf)?;
        Some(buf)
    } else {
        None
    };
    #[cfg(not(feature = "birefnet-cuda"))]
    let _ = (resizer, preprocess_birefnet);

    Ok(tx
        .send(Ok(DecodedInputFrame {
            index,
            w,
            h,
            rgba,
            #[cfg(feature = "birefnet-cuda")]
            birefnet_nchw_f16,
            delay_ms,
            total_hint,
        }))
        .is_ok())
}

fn frame_delay_ms(frame: &image::Frame) -> u32 {
    let (num, den) = frame.delay().numer_denom_ms();
    if den == 0 {
        33
    } else {
        ((num as f64 / den as f64).round() as u32).max(10)
    }
}

fn count_webp_anmf_frames(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return None;
    }
    let mut pos = 12usize;
    let mut count = 0usize;
    while pos + 8 <= bytes.len() {
        let fourcc = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
        if fourcc == b"ANMF" {
            count += 1;
        }
        let padded = size.saturating_add(size & 1);
        pos = pos.checked_add(8)?.checked_add(padded)?;
    }
    (count > 0).then_some(count)
}

fn count_apng_frames(bytes: &[u8]) -> Option<usize> {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if bytes.len() < 8 || &bytes[0..8] != PNG_SIG {
        return None;
    }
    let mut pos = 8usize;
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().ok()?) as usize;
        let kind = &bytes[pos + 4..pos + 8];
        if kind == b"acTL" && pos + 12 <= bytes.len() && len >= 4 {
            let n = u32::from_be_bytes(bytes[pos + 8..pos + 12].try_into().ok()?) as usize;
            return (n > 0).then_some(n);
        }
        pos = pos.checked_add(12)?.checked_add(len)?;
    }
    None
}

fn count_gif_frames(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 13 || (&bytes[0..6] != b"GIF87a" && &bytes[0..6] != b"GIF89a") {
        return None;
    }
    let packed = bytes[10];
    let mut pos = 13usize;
    if (packed & 0x80) != 0 {
        let gct_len = 3usize * (1usize << ((packed & 0x07) + 1));
        pos = pos.checked_add(gct_len)?;
    }
    let mut count = 0usize;
    while pos < bytes.len() {
        match bytes[pos] {
            0x3B => break,
            0x21 => {
                pos += 2;
                while pos < bytes.len() {
                    let sub = bytes[pos] as usize;
                    pos += 1;
                    if sub == 0 {
                        break;
                    }
                    pos = pos.checked_add(sub)?;
                }
            }
            0x2C => {
                count += 1;
                if pos + 10 > bytes.len() {
                    break;
                }
                let img_packed = bytes[pos + 9];
                pos += 10;
                if (img_packed & 0x80) != 0 {
                    let lct_len = 3usize * (1usize << ((img_packed & 0x07) + 1));
                    pos = pos.checked_add(lct_len)?;
                }
                if pos >= bytes.len() {
                    break;
                }
                pos += 1; // LZW minimum code size
                while pos < bytes.len() {
                    let sub = bytes[pos] as usize;
                    pos += 1;
                    if sub == 0 {
                        break;
                    }
                    pos = pos.checked_add(sub)?;
                }
            }
            _ => break,
        }
    }
    (count > 0).then_some(count)
}

fn decode_media_stream(
    path: &Path,
    preprocess_birefnet: bool,
    cancel: &AtomicBool,
    tx: &Sender<Result<DecodedInputFrame>>,
) -> Result<()> {
    let ext = media_extension(path);
    if is_video_extension(&ext) {
        return decode_video_stream(path, preprocess_birefnet, cancel, tx);
    }

    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let mut resizer = None;

    if ext == "gif" {
        let total_hint = count_gif_frames(&bytes);
        let dec = image::codecs::gif::GifDecoder::new(Cursor::new(&bytes))?;
        for (idx, frame_res) in dec.into_frames().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let frame = frame_res?;
            let delay_ms = frame_delay_ms(&frame);
            let buf = frame.into_buffer();
            let (w, h) = (buf.width(), buf.height());
            if !send_decoded_frame(
                tx,
                &mut resizer,
                preprocess_birefnet,
                idx,
                w,
                h,
                buf.into_raw(),
                delay_ms,
                total_hint,
            )? {
                break;
            }
        }
        return Ok(());
    }

    if ext == "webp" {
        if let Ok(dec) = Decoder::new(&bytes) {
            let total_hint = count_webp_anmf_frames(&bytes);
            let mut prev_ts = 0i32;
            let mut sent_any = false;
            for (idx, f) in dec.into_iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(());
                }
                let (w, h) = f.dimensions();
                let ts = f.timestamp();
                let delta = ts - prev_ts;
                let delay_ms = if delta <= 0 {
                    100
                } else {
                    (delta as u32).max(10)
                };
                prev_ts = ts;
                sent_any = true;
                if !send_decoded_frame(
                    tx,
                    &mut resizer,
                    preprocess_birefnet,
                    idx,
                    w,
                    h,
                    f.data().to_vec(),
                    delay_ms,
                    total_hint,
                )? {
                    return Ok(());
                }
            }
            if sent_any {
                return Ok(());
            }
        }
        let frames = decode_webp_bytes(&bytes)?;
        let total = frames.len();
        for (idx, f) in frames.into_iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            if !send_decoded_frame(
                tx,
                &mut resizer,
                preprocess_birefnet,
                idx,
                f.w,
                f.h,
                f.rgba,
                f.delay_ms,
                Some(total),
            )? {
                break;
            }
        }
        return Ok(());
    }

    if ext == "apng" || ext == "png" {
        let dec = image::codecs::png::PngDecoder::new(Cursor::new(&bytes))?;
        if dec.is_apng()? {
            let total_hint = count_apng_frames(&bytes);
            for (idx, frame_res) in dec.apng()?.into_frames().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let frame = frame_res?;
                let delay_ms = frame_delay_ms(&frame);
                let buf = frame.into_buffer();
                let (w, h) = (buf.width(), buf.height());
                if !send_decoded_frame(
                    tx,
                    &mut resizer,
                    preprocess_birefnet,
                    idx,
                    w,
                    h,
                    buf.into_raw(),
                    delay_ms,
                    total_hint,
                )? {
                    break;
                }
            }
            return Ok(());
        }
    }

    let rgba = image::load_from_memory(&bytes)?.to_rgba8();
    let (w, h) = (rgba.width(), rgba.height());
    let _ = send_decoded_frame(
        tx,
        &mut resizer,
        preprocess_birefnet,
        0,
        w,
        h,
        rgba.into_raw(),
        33,
        Some(1),
    )?;
    Ok(())
}

fn collect_image_frames(frames: Vec<image::Frame>) -> Vec<ProcessedFrame> {
    frames
        .into_iter()
        .map(|f| {
            let delay_ms = frame_delay_ms(&f);
            let buf = f.into_buffer();
            ProcessedFrame {
                w: buf.width(),
                h: buf.height(),
                rgba: buf.into_raw(),
                delay_ms,
            }
        })
        .collect()
}

fn decode_video_stream(
    path: &Path,
    preprocess_birefnet: bool,
    cancel: &AtomicBool,
    tx: &Sender<Result<DecodedInputFrame>>,
) -> Result<()> {
    let info = probe_video_stream(path)?;
    let delay_ms = (1000.0 / info.fps).round().clamp(10.0, 2000.0) as u32;
    let frame_bytes = (info.disp_w as usize) * (info.disp_h as usize) * 4;

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-i"]).arg(path);
    if info.needs_sar_scale {
        cmd.args([
            "-vf",
            &format!(
                "scale={}:{}:flags=bilinear,setsar=1",
                info.disp_w, info.disp_h
            ),
        ]);
    }
    let mut child = cmd
        .args(["-f", "rawvideo", "-pix_fmt", "rgba", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn ffmpeg for video decoding")?;

    let mut stdout = BufReader::new(
        child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("ffmpeg stdout missing"))?,
    );

    let mut resizer = None;
    let mut index = 0usize;
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            break;
        }
        let mut buf = vec![0u8; frame_bytes];
        if let Err(err) = stdout.read_exact(&mut buf) {
            if err.kind() == std::io::ErrorKind::UnexpectedEof {
                break;
            }
            return Err(err).context("read raw frame from ffmpeg");
        }
        if !send_decoded_frame(
            tx,
            &mut resizer,
            preprocess_birefnet,
            index,
            info.disp_w,
            info.disp_h,
            buf,
            delay_ms,
            info.nb_frames,
        )? {
            let _ = child.kill();
            break;
        }
        index += 1;
    }

    let _ = child.wait();
    Ok(())
}

fn decode_video_single_frame(path: &Path, frame_index: usize) -> Result<PreviewFrameDecode> {
    let info = probe_video_stream(path)?;
    let delay_ms = (1000.0 / info.fps).round().clamp(10.0, 2000.0) as u32;
    let clamped = match info.nb_frames {
        Some(n) if n > 0 => frame_index.min(n - 1),
        _ => frame_index,
    };
    let frame_bytes = (info.disp_w as usize) * (info.disp_h as usize) * 4;

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error"]);
    if clamped > 0 {
        let seek_secs = clamped as f64 / info.fps.max(1.0);
        cmd.args(["-ss", &format!("{seek_secs:.3}")]);
    }
    cmd.arg("-i").arg(path);
    if info.needs_sar_scale {
        cmd.args([
            "-vf",
            &format!(
                "scale={}:{}:flags=bilinear,setsar=1",
                info.disp_w, info.disp_h
            ),
        ]);
    }
    let out = cmd
        .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
        .output()
        .context("failed to invoke ffmpeg for single frame preview")?;
    if !out.status.success() || out.stdout.len() < frame_bytes {
        // Fallback to frame 0 if seek landed past EOF on VFR/unindexed stream.
        if clamped > 0 {
            return decode_video_single_frame(path, 0);
        }
        return Err(anyhow!(
            "ffmpeg single-frame decode failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }

    Ok(PreviewFrameDecode {
        frame: ProcessedFrame {
            w: info.disp_w,
            h: info.disp_h,
            rgba: out.stdout[..frame_bytes].to_vec(),
            delay_ms,
        },
        total_frames: info.nb_frames,
        clamped_index: clamped,
    })
}

struct ProbedVideo {
    disp_w: u32,
    disp_h: u32,
    needs_sar_scale: bool,
    fps: f64,
    nb_frames: Option<usize>,
}

fn probe_video_stream(path: &Path) -> Result<ProbedVideo> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,sample_aspect_ratio,r_frame_rate,avg_frame_rate,nb_frames,duration:stream_side_data=rotation:stream_tags=rotate",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .context("failed to invoke ffprobe")?;
    if !out.status.success() {
        return Err(anyhow!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let val: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let stream = val
        .get("streams")
        .and_then(|s| s.as_array())
        .and_then(|a| a.first())
        .ok_or_else(|| anyhow!("no video stream in {}", path.display()))?;
    let w = stream
        .get("width")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| anyhow!("missing video width"))? as u32;
    let h = stream
        .get("height")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| anyhow!("missing video height"))? as u32;
    let sar = stream
        .get("sample_aspect_ratio")
        .and_then(|v| v.as_str())
        .and_then(parse_sar);
    let rotation = extract_stream_rotation(stream);
    let (disp_w, disp_h, needs_sar_scale) = compute_display_geometry(w, h, sar, rotation);
    let fps = stream
        .get("avg_frame_rate")
        .or_else(|| stream.get("r_frame_rate"))
        .and_then(|v| v.as_str())
        .and_then(parse_rate)
        .unwrap_or(30.0);
    let duration_s = stream
        .get("duration")
        .and_then(|v| v.as_str())
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|&d| d.is_finite() && d > 0.0);
    let nb_frames = stream
        .get("nb_frames")
        .and_then(|v| v.as_str())
        .and_then(|s| s.parse::<usize>().ok())
        .or_else(|| duration_s.map(|d| (d * fps).round().max(1.0) as usize));
    Ok(ProbedVideo {
        disp_w,
        disp_h,
        needs_sar_scale,
        fps,
        nb_frames,
    })
}

fn extract_stream_rotation(stream: &serde_json::Value) -> i32 {
    if let Some(side_data) = stream.get("side_data_list").and_then(|v| v.as_array()) {
        for item in side_data {
            if let Some(rot) = item.get("rotation").and_then(|v| v.as_i64()) {
                return rot as i32;
            }
            if let Some(rot) = item.get("rotation").and_then(|v| v.as_f64()) {
                return rot.round() as i32;
            }
        }
    }
    if let Some(rot_str) = stream
        .get("tags")
        .and_then(|t| t.get("rotate"))
        .and_then(|v| v.as_str())
    {
        if let Ok(rot) = rot_str.trim().parse::<f64>() {
            return rot.round() as i32;
        }
    }
    0
}

fn parse_sar(raw: &str) -> Option<(u32, u32)> {
    let (a, b) = raw.split_once(':').or_else(|| raw.split_once('/'))?;
    let num: u32 = a.trim().parse().ok()?;
    let den: u32 = b.trim().parse().ok()?;
    if num > 0 && den > 0 {
        Some((num, den))
    } else {
        None
    }
}

fn compute_display_geometry(
    w: u32,
    h: u32,
    sar: Option<(u32, u32)>,
    rotation_deg: i32,
) -> (u32, u32, bool) {
    let swap = rotation_deg.rem_euclid(180) == 90;
    let (rw, rh) = if swap { (h, w) } else { (w, h) };
    let Some((sn, sd)) = sar else {
        return (rw.max(1), rh.max(1), false);
    };
    if sn == sd {
        return (rw.max(1), rh.max(1), false);
    }
    let (sw, sh) = if sn > sd {
        let scaled_w = ((rw as f64) * (sn as f64) / (sd as f64)).round() as u32;
        (scaled_w.max(2), rh.max(1))
    } else {
        let scaled_h = ((rh as f64) * (sd as f64) / (sn as f64)).round() as u32;
        (rw.max(1), scaled_h.max(2))
    };
    (sw, sh, sw != rw || sh != rh)
}

fn parse_rate(raw: &str) -> Option<f64> {
    let (a, b) = raw.split_once('/')?;
    let num: f64 = a.parse().ok()?;
    let den: f64 = b.parse().ok()?;
    if den > 0.0 && num > 0.0 {
        Some((num / den).clamp(1.0, 240.0))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_animated_webp_with_alpha_in_memory() {
        let f0 = [255u8, 80, 120, 200].repeat(32 * 32);
        let f1 = [80u8, 180, 255, 128].repeat(32 * 32);
        let frames = vec![
            ProcessedFrame {
                w: 32,
                h: 32,
                rgba: f0,
                delay_ms: 80,
            },
            ProcessedFrame {
                w: 32,
                h: 32,
                rgba: f1,
                delay_ms: 80,
            },
        ];

        let webp = encode_animated_webp(&frames, 90.0).expect("encode webp");
        assert!(webp.starts_with(b"RIFF"));
        assert!(webp.len() > 32);

        let dec = image::codecs::webp::WebPDecoder::new(Cursor::new(&webp)).expect("decode webp");
        assert!(dec.has_animation());
    }

    #[test]
    fn decodes_and_auto_crops_webp_with_alpha() {
        let mut rgba0 = vec![0u8; 32 * 32 * 4];
        let mut rgba1 = vec![0u8; 32 * 32 * 4];
        for y in 10..20 {
            for x in 12..22 {
                let off = (y * 32 + x) * 4;
                rgba0[off..off + 4].copy_from_slice(&[200, 120, 60, 255]);
                rgba1[off..off + 4].copy_from_slice(&[80, 180, 220, 255]);
            }
        }
        let frames = vec![
            ProcessedFrame {
                w: 32,
                h: 32,
                rgba: rgba0,
                delay_ms: 50,
            },
            ProcessedFrame {
                w: 32,
                h: 32,
                rgba: rgba1,
                delay_ms: 50,
            },
        ];
        let webp = encode_animated_webp(&frames, 90.0).expect("encode webp");
        let tmp = std::env::temp_dir().join(format!("anima-ai-crop-{}.webp", std::process::id()));
        std::fs::write(&tmp, &webp).expect("write temp webp");

        let (asset, crop) = auto_crop_media_to_asset(&tmp, OutputFormat::AnimatedWebP, 8, 2, 90.0)
            .expect("auto crop webp");
        let _ = std::fs::remove_file(&tmp);

        let crop = crop.expect("crop rect present");
        assert_eq!(
            crop,
            CropRect {
                x: 10,
                y: 8,
                w: 14,
                h: 14
            }
        );
        assert_eq!(asset.width, 14);
        assert_eq!(asset.height, 14);
        assert_eq!(asset.frame_count, 2);
    }

    #[test]
    fn display_geometry_handles_sar_and_rotation() {
        assert_eq!(
            compute_display_geometry(1080, 1920, Some((1, 1)), 0),
            (1080, 1920, false)
        );
        assert_eq!(
            compute_display_geometry(1920, 1080, None, -90),
            (1080, 1920, false)
        );
        assert_eq!(
            compute_display_geometry(720, 480, Some((32, 27)), 0),
            (853, 480, true)
        );
    }
}
