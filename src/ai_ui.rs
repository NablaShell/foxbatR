//! AI asset-preparation UI panel: single-frame Burn cache with instant live
//! post-processing preview, streaming full-animation pipeline, Uniform Auto-Crop,
//! real-time GPU Chroma Key + Despill preview & eyedropper, and atomic `.mdaa` export.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anima_ai::{
    apply_mask_and_decontaminate, auto_crop_media_to_asset, decode_media_frame_at,
    detect_birefnet_artifacts, resolve_birefnet_artifacts_from, save_asset_into_mdaa,
    save_track_chroma_key_into_mdaa, start_matting_job_with_birefnet, AiSessionManager,
    BirefNetArtifacts, BirefNetManager, ChromaKeyPatch, CropRect, EncodedAsset, ExecutionBackend,
    InferenceResolution, MattingConfig, MattingParams, MattingProgress, ModelKind, OutputFormat,
    PackAssetInsert, PreviewFrameDecode, SegmentationEngine,
};
use eframe::egui;
use egui::{Color32, ColorImage, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2};

use crate::i18n::{tr, Lang, TextKey};
use crate::mdaa::ChromaKeyCfg;
use crate::platform::wgpu_renderer::ChromaSpriteCallback;
use crate::platform::{ChromaKeyParams, OverlayAssetFrames};
use crate::runtime::PackRuntime;

const GREEN: Color32 = Color32::from_rgb(92, 220, 140);
const AMBER: Color32 = Color32::from_rgb(255, 199, 90);
const RED: Color32 = Color32::from_rgb(255, 110, 110);
const DIM: Color32 = Color32::from_rgb(148, 155, 170);

type DecodeFrameRx = Receiver<Result<(u64, PreviewFrameDecode), String>>;
type SingleInferRx = Receiver<Result<(u64, Vec<f32>), String>>;
type CropJobRx = Receiver<Result<(EncodedAsset, Option<CropRect>), String>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewBackground {
    Checkerboard,
    Black,
    White,
    Green,
}

impl PreviewBackground {
    pub fn label(self, lang: Lang) -> &'static str {
        match self {
            Self::Checkerboard => lang.pick("Checkerboard", "Шахматка"),
            Self::Black => lang.pick("Black", "Чёрный"),
            Self::White => lang.pick("White", "Белый"),
            Self::Green => lang.pick("Green", "Зелёный"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MattingPreset {
    AnimeCrisp,
    SoftHair,
    AggressiveClean,
}

impl MattingPreset {
    pub fn label(self, lang: Lang) -> &'static str {
        match self {
            Self::AnimeCrisp => lang.pick("Anime / Crisp Edge", "Аниме / Чёткий контур"),
            Self::SoftHair => lang.pick("Soft Edge / Hair", "Мягкие края / Волосы"),
            Self::AggressiveClean => lang.pick("Aggressive Clean", "Агрессивная очистка фона"),
        }
    }

    pub fn params(self) -> MattingParams {
        match self {
            Self::AnimeCrisp => MattingParams {
                threshold: 0.52,
                feather: 0.08,
                edge_shrink_px: 0.6,
                decontaminate: true,
                temporal_ema: 0.30,
            },
            Self::SoftHair => MattingParams {
                threshold: 0.45,
                feather: 0.24,
                edge_shrink_px: 0.2,
                decontaminate: true,
                temporal_ema: 0.40,
            },
            Self::AggressiveClean => MattingParams {
                threshold: 0.62,
                feather: 0.12,
                edge_shrink_px: 1.6,
                decontaminate: true,
                temporal_ema: 0.35,
            },
        }
    }
}

#[derive(Clone)]
struct PreviewCache {
    frame_index: usize,
    total_frames: Option<usize>,
    w: u32,
    h: u32,
    original_rgba: Arc<[u8]>,
    raw_mask: Option<Vec<f32>>,
    masked_rgba: Option<Arc<[u8]>>,
}

pub struct AssetPrepState {
    session_mgr: Arc<Mutex<AiSessionManager>>,
    birefnet_mgr: BirefNetManager,
    birefnet_cuda_available: bool,

    pub input_path: String,
    pub engine: SegmentationEngine,
    pub model_path: String,
    pub birefnet_path: String,
    pub model_kind: ModelKind,
    pub inference_resolution: InferenceResolution,
    pub batch_size: usize,
    pub output_format: OutputFormat,

    pub matting_params: MattingParams,
    pub auto_crop: bool,
    pub webp_quality: f32,

    pub chroma: ChromaKeyCfg,
    pub eyedropper: bool,
    pub selected_track: usize,

    pub preview_frame_idx: usize,
    pub preview_bg: PreviewBackground,
    pub compare_hold_before: bool,
    pub compare_toggle_before: bool,

    preview_cache: Option<PreviewCache>,
    preview_texture: Option<egui::TextureHandle>,
    preview_rgba: Option<(u32, u32, Arc<[u8]>)>,
    preview_gen: u64,
    preview_req_id: u64,
    pub preview_zoom: f32,
    pub preview_pan: Vec2,

    decode_rx: Option<DecodeFrameRx>,
    single_infer_rx: Option<SingleInferRx>,
    crop_rx: Option<CropJobRx>,
    job_rx: Option<Receiver<MattingProgress>>,
    cancel_token: Arc<AtomicBool>,
    frames_done: usize,
    total_hint: Option<usize>,
    frames_fps: f64,
    eta_secs: Option<f64>,
    progress_text: String,
    encoded_result: Option<EncodedAsset>,

    pub target_pack_path: String,
    pub entry_path: String,
    pub track_name: String,
    pub replace_track: Option<usize>,
    pub interactive: bool,
    pub draggable: bool,
    pub start_visible: bool,
    status: Option<(bool, String)>,
}

impl Default for AssetPrepState {
    fn default() -> Self {
        Self::new()
    }
}

impl AssetPrepState {
    pub fn new() -> Self {
        let detected_weights = anima_ai::detect_model_weights(None)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let detected_birefnet = detect_birefnet_artifacts(None);
        let birefnet_path = detected_birefnet
            .as_ref()
            .and_then(|a| a.plan_path.parent())
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let birefnet_cuda_available = BirefNetManager::is_cuda_available();
        let default_engine = if SegmentationEngine::BiRefNetCuda.is_compiled()
            && birefnet_cuda_available
            && detected_birefnet.is_some()
        {
            SegmentationEngine::BiRefNetCuda
        } else {
            SegmentationEngine::IsNetAnimeWgpu
        };
        Self {
            session_mgr: Arc::new(Mutex::new(AiSessionManager::new())),
            birefnet_mgr: BirefNetManager::new(),
            birefnet_cuda_available,
            input_path: String::new(),
            engine: default_engine,
            model_path: detected_weights,
            birefnet_path,
            model_kind: ModelKind::IsNetAnime,
            inference_resolution: InferenceResolution::Detailed1024,
            batch_size: 4,
            output_format: OutputFormat::AnimatedWebP,
            matting_params: MattingParams::default(),
            auto_crop: true,
            webp_quality: 88.0,
            chroma: ChromaKeyCfg::default(),
            eyedropper: false,
            selected_track: 0,
            preview_frame_idx: 0,
            preview_bg: PreviewBackground::Checkerboard,
            compare_hold_before: false,
            compare_toggle_before: false,
            preview_cache: None,
            preview_texture: None,
            preview_rgba: None,
            preview_gen: 1,
            preview_req_id: 0,
            preview_zoom: 1.0,
            preview_pan: Vec2::ZERO,
            decode_rx: None,
            single_infer_rx: None,
            crop_rx: None,
            job_rx: None,
            cancel_token: Arc::new(AtomicBool::new(false)),
            frames_done: 0,
            total_hint: None,
            frames_fps: 0.0,
            eta_secs: None,
            progress_text: "Готово к работе".to_string(),
            encoded_result: None,
            target_pack_path: String::new(),
            entry_path: "assets/ai_mascot.webp".to_string(),
            track_name: "AI Mascot".to_string(),
            replace_track: None,
            interactive: true,
            draggable: true,
            start_visible: true,
            status: None,
        }
    }

    pub fn is_busy(&self) -> bool {
        self.job_rx.is_some()
            || self.crop_rx.is_some()
            || self.decode_rx.is_some()
            || self.single_infer_rx.is_some()
    }

    fn resolve_birefnet_artifacts(&self) -> Option<BirefNetArtifacts> {
        let p = Path::new(self.birefnet_path.trim());
        resolve_birefnet_artifacts_from(p).or_else(|| detect_birefnet_artifacts(Some(p)))
    }

    fn has_active_engine_weights(&self) -> bool {
        match self.engine {
            SegmentationEngine::BiRefNetCuda => self.resolve_birefnet_artifacts().is_some(),
            SegmentationEngine::IsNetAnimeWgpu => Path::new(self.model_path.trim()).is_file(),
        }
    }

    /// Release GPU VRAM held by Burn / BiRefNet immediately when idle.
    pub fn unload_vram(&mut self) {
        let mut freed = false;
        if self.birefnet_mgr.is_loaded() {
            self.birefnet_mgr.unload();
            freed = true;
        }
        if let Ok(mut mgr) = self.session_mgr.lock() {
            if mgr.is_loaded() {
                mgr.unload();
                freed = true;
            }
        }
        if freed {
            self.status = Some((false, "VRAM выгружена (VRAM: Free 0 MB)".to_string()));
        }
    }

    /// Poll background decoder, single-frame preview, Auto-Crop, and full-batch workers.
    /// Returns `true` if any background task is still running.
    pub fn poll_background(&mut self, ctx: &egui::Context) -> bool {
        if !self.is_busy() {
            self.birefnet_mgr.check_idle_unload();
        }
        self.poll_decode(ctx);
        self.poll_single_infer(ctx);
        self.poll_crop(ctx);
        self.poll_matting(ctx);
        self.is_busy()
    }

    fn poll_decode(&mut self, ctx: &egui::Context) {
        let Some(rx) = self.decode_rx.as_ref() else {
            return;
        };
        match rx.try_recv() {
            Ok(Ok((req_id, dec))) => {
                self.decode_rx = None;
                if req_id != self.preview_req_id {
                    return;
                }
                self.preview_frame_idx = dec.clamped_index;
                let w = dec.frame.w;
                let h = dec.frame.h;
                let orig: Arc<[u8]> = Arc::from(dec.frame.rgba.into_boxed_slice());
                self.preview_cache = Some(PreviewCache {
                    frame_index: dec.clamped_index,
                    total_frames: dec.total_frames,
                    w,
                    h,
                    original_rgba: Arc::clone(&orig),
                    raw_mask: None,
                    masked_rgba: None,
                });
                self.set_preview_display(ctx, w, h, orig);
                if self.has_active_engine_weights() {
                    self.start_single_frame_infer();
                } else {
                    self.progress_text = match self.engine {
                        SegmentationEngine::BiRefNetCuda => format!(
                            "Кадр #{} загружен ({}×{}). Выберите weights_fp16.bin / graph_plan.json для live-превью",
                            dec.clamped_index, w, h
                        ),
                        SegmentationEngine::IsNetAnimeWgpu => format!(
                            "Кадр #{} загружен ({}×{}). Выберите веса .bpk для live-превью",
                            dec.clamped_index, w, h
                        ),
                    };
                }
            }
            Ok(Err(err)) => {
                self.status = Some((true, format!("Ошибка декодирования превью: {err}")));
                self.decode_rx = None;
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                self.decode_rx = None;
            }
        }
    }

    fn poll_single_infer(&mut self, ctx: &egui::Context) {
        let Some(rx) = self.single_infer_rx.as_ref() else {
            return;
        };
        match rx.try_recv() {
            Ok(Ok((req_id, raw_mask))) => {
                self.single_infer_rx = None;
                if req_id != self.preview_req_id {
                    return;
                }
                if let Some(cache) = self.preview_cache.as_mut() {
                    if raw_mask.len() == (cache.w as usize) * (cache.h as usize) {
                        cache.raw_mask = Some(raw_mask);
                        self.progress_text = format!(
                            "Live-превью кадра #{}: ползунки обновляют край мгновенно (без нейросети)",
                            cache.frame_index
                        );
                        self.status = None;
                        self.reapply_preview_postprocess(ctx);
                    }
                }
            }
            Ok(Err(err)) => {
                self.single_infer_rx = None;
                self.progress_text = format!("Ошибка Burn превью: {err}");
                self.status = Some((true, err));
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                self.single_infer_rx = None;
            }
        }
    }

    fn poll_crop(&mut self, ctx: &egui::Context) {
        let Some(rx) = self.crop_rx.as_ref() else {
            return;
        };
        match rx.try_recv() {
            Ok(Ok((asset, crop))) => {
                if asset.format == OutputFormat::AnimatedWebP {
                    if let Ok(frames) = anima_ai::decode_webp_bytes(&asset.bytes) {
                        if let Some(first) = frames.into_iter().next() {
                            let rgba: Arc<[u8]> = Arc::from(first.rgba.into_boxed_slice());
                            self.set_preview_display(ctx, first.w, first.h, rgba);
                        }
                    }
                }
                let msg = match crop {
                    Some(c) => format!(
                        "Auto-Crop: {}×{} (область {}×{} в {},{})",
                        asset.width, asset.height, c.w, c.h, c.x, c.y
                    ),
                    None => format!(
                        "Непрозрачные пиксели не найдены; кодировано {}×{}",
                        asset.width, asset.height
                    ),
                };
                self.progress_text = msg.clone();
                self.status = Some((false, msg));
                self.encoded_result = Some(asset);
                self.crop_rx = None;
            }
            Ok(Err(err)) => {
                self.progress_text = format!("Ошибка Auto-Crop: {err}");
                self.status = Some((true, self.progress_text.clone()));
                self.crop_rx = None;
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                self.crop_rx = None;
            }
        }
    }

    fn poll_matting(&mut self, ctx: &egui::Context) {
        let Some(rx) = self.job_rx.take() else {
            return;
        };
        let mut keep = true;
        loop {
            match rx.try_recv() {
                Ok(MattingProgress::Started { total_hint }) => {
                    self.total_hint = total_hint;
                    self.frames_done = 0;
                    self.frames_fps = 0.0;
                    self.eta_secs = None;
                    self.progress_text = match total_hint {
                        Some(n) => format!("Обработка: кадр 0/{n}..."),
                        None => "Потоковая обработка...".to_string(),
                    };
                }
                Ok(MattingProgress::FrameProgress {
                    frames_done,
                    total_hint,
                    fps,
                    eta_secs,
                }) => {
                    self.total_hint = total_hint.or(self.total_hint);
                    self.frames_done = frames_done;
                    self.frames_fps = fps;
                    self.eta_secs = eta_secs;
                    self.progress_text =
                        format_progress_line(self.frames_done, self.total_hint, fps, eta_secs);
                }
                Ok(MattingProgress::PreviewFrame {
                    frame_index,
                    total_hint,
                    w,
                    h,
                    rgba,
                    fps,
                    eta_secs,
                }) => {
                    self.total_hint = total_hint.or(self.total_hint);
                    self.frames_done = frame_index + 1;
                    self.frames_fps = fps;
                    self.eta_secs = eta_secs;
                    self.progress_text =
                        format_progress_line(self.frames_done, self.total_hint, fps, eta_secs);
                    self.set_preview_display(ctx, w, h, rgba);
                }
                Ok(MattingProgress::Encoding {
                    frames_done,
                    format,
                }) => {
                    self.frames_done = frames_done;
                    self.eta_secs = Some(0.0);
                    let fmt_label = match format {
                        OutputFormat::AnimatedWebP => "Animated WebP",
                        OutputFormat::WebmVp9 => "WebM VP9",
                    };
                    self.progress_text =
                        format!("Кодирование {fmt_label} ({frames_done} кадров)...");
                }
                Ok(MattingProgress::Finished(asset)) => {
                    self.eta_secs = Some(0.0);
                    self.progress_text = format!(
                        "Готово: {}×{}, {} кадров ({} КБ)",
                        asset.width,
                        asset.height,
                        asset.frame_count,
                        asset.bytes.len() / 1024
                    );
                    self.status = Some((false, self.progress_text.clone()));
                    self.encoded_result = Some(asset);
                    keep = false;
                    break;
                }
                Ok(MattingProgress::Cancelled) => {
                    self.progress_text = "Отменено".to_string();
                    self.status = Some((false, "Обработка отменена пользователем".to_string()));
                    keep = false;
                    break;
                }
                Ok(MattingProgress::Failed(err)) => {
                    self.progress_text = format!("Ошибка: {err}");
                    self.status = Some((true, err));
                    keep = false;
                    break;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    keep = false;
                    break;
                }
            }
        }
        if keep {
            self.job_rx = Some(rx);
        }
    }

    fn reset_preview_view(&mut self) {
        self.preview_zoom = 1.0;
        self.preview_pan = Vec2::ZERO;
    }

    fn set_preview_display(&mut self, ctx: &egui::Context, w: u32, h: u32, rgba: Arc<[u8]>) {
        self.preview_gen = self.preview_gen.saturating_add(1);
        let expected = (w as usize) * (h as usize) * 4;
        if rgba.len() >= expected && w > 0 && h > 0 {
            let color_img =
                ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba[..expected]);
            match self.preview_texture.as_mut() {
                Some(handle) if handle.size() == [w as usize, h as usize] => {
                    handle.set(color_img, egui::TextureOptions::LINEAR);
                }
                _ => {
                    self.preview_texture = Some(ctx.load_texture(
                        "anima_ai_preview_tex",
                        color_img,
                        egui::TextureOptions::LINEAR,
                    ));
                }
            }
        }
        self.preview_rgba = Some((w, h, rgba));
    }

    /// Re-apply threshold, feather, fractional shrink, and color decontamination
    /// on the cached single-frame raw mask in milliseconds without calling ONNX.
    fn reapply_preview_postprocess(&mut self, ctx: &egui::Context) {
        let Some(cache) = self.preview_cache.as_mut() else {
            return;
        };
        let Some(raw_mask) = cache.raw_mask.as_deref() else {
            return;
        };
        let w = cache.w;
        let h = cache.h;
        let mut out_rgba = cache.original_rgba.to_vec();
        apply_mask_and_decontaminate(
            &mut out_rgba,
            raw_mask,
            w as usize,
            h as usize,
            &self.matting_params,
        );
        let masked: Arc<[u8]> = Arc::from(out_rgba.into_boxed_slice());
        cache.masked_rgba = Some(Arc::clone(&masked));
        self.set_preview_display(ctx, w, h, masked);
    }

    pub fn set_input_file(&mut self, path: PathBuf) {
        self.input_path = path.to_string_lossy().into_owned();
        self.preview_frame_idx = 0;
        self.start_preview_decode(path, 0, true);
    }

    fn start_preview_decode(&mut self, path: PathBuf, frame_idx: usize, reset_view: bool) {
        if reset_view {
            self.reset_preview_view();
        }
        self.preview_req_id = self.preview_req_id.saturating_add(1);
        let req_id = self.preview_req_id;
        let (tx, rx) = mpsc::channel();
        self.decode_rx = Some(rx);
        self.progress_text = format!("Загрузка кадра #{frame_idx} для превью...");
        std::thread::Builder::new()
            .name("anima-ui-preview-decode".to_string())
            .spawn(move || {
                let res = decode_media_frame_at(&path, frame_idx)
                    .map(|dec| (req_id, dec))
                    .map_err(|e| format!("{e:#}"));
                let _ = tx.send(res);
            })
            .ok();
    }

    fn start_single_frame_infer(&mut self) {
        let Some(cache) = self.preview_cache.as_ref() else {
            return;
        };
        let rgba = Arc::clone(&cache.original_rgba);
        let w = cache.w;
        let h = cache.h;
        let frame_idx = cache.frame_index;

        match self.engine {
            SegmentationEngine::BiRefNetCuda => {
                let Some(artifacts) = self.resolve_birefnet_artifacts() else {
                    self.progress_text =
                        "Не найдены graph_plan.json и weights_fp16.bin для BiRefNet-ToonOut"
                            .to_string();
                    return;
                };
                if let Ok(mut mgr) = self.session_mgr.lock() {
                    if mgr.is_loaded() {
                        mgr.unload();
                    }
                }
                self.preview_req_id = self.preview_req_id.saturating_add(1);
                let req_id = self.preview_req_id;
                let (tx, rx) = mpsc::channel();
                self.single_infer_rx = Some(rx);
                let birefnet_mgr = self.birefnet_mgr.clone();
                let was_loaded = birefnet_mgr.is_loaded();
                self.progress_text = if was_loaded {
                    format!("BiRefNet CUDA расчёт маски превью (кадр #{frame_idx})...")
                } else {
                    format!(
                        "Lazy Load BiRefNet VRAM (~1.95 GB) + расчёт маски (кадр #{frame_idx})..."
                    )
                };
                std::thread::Builder::new()
                    .name("anima-ui-birefnet-preview".to_string())
                    .spawn(move || {
                        let res = birefnet_mgr
                            .infer_single_frame_raw_mask(
                                &artifacts.plan_path,
                                &artifacts.weights_path,
                                &rgba,
                                w,
                                h,
                            )
                            .map(|mask| (req_id, mask))
                            .map_err(|e| format!("{e:#}"));
                        let _ = tx.send(res);
                    })
                    .ok();
            }
            SegmentationEngine::IsNetAnimeWgpu => {
                let model_path = PathBuf::from(self.model_path.trim());
                if !model_path.is_file() {
                    return;
                }
                if self.birefnet_mgr.is_loaded() {
                    self.birefnet_mgr.unload();
                }
                let kind = self.model_kind;
                let resolution = self.inference_resolution;
                let session_mgr = Arc::clone(&self.session_mgr);
                self.preview_req_id = self.preview_req_id.saturating_add(1);
                let req_id = self.preview_req_id;
                let (tx, rx) = mpsc::channel();
                self.single_infer_rx = Some(rx);
                self.progress_text =
                    format!("Burn GPU расчёт маски превью (кадр #{frame_idx})...");
                std::thread::Builder::new()
                    .name("anima-ui-preview-infer".to_string())
                    .spawn(move || {
                        let res = (|| -> Result<(u64, Vec<f32>), String> {
                            let mut mgr = session_mgr
                                .lock()
                                .map_err(|_| "AI session lock poisoned".to_string())?;
                            let mask = mgr
                                .infer_single_frame_raw_mask(
                                    &model_path,
                                    kind,
                                    resolution,
                                    &rgba,
                                    w,
                                    h,
                                )
                                .map_err(|e| format!("{e:#}"))?;
                            Ok((req_id, mask))
                        })();
                        let _ = tx.send(res);
                    })
                    .ok();
            }
        }
    }

    fn start_auto_crop_only(&mut self, path: PathBuf) {
        let fmt = self.output_format;
        let quality = self.webp_quality;
        let (tx, rx) = mpsc::channel();
        self.crop_rx = Some(rx);
        self.progress_text = "Auto-Crop анимации...".to_string();
        std::thread::Builder::new()
            .name("anima-ui-autocrop".to_string())
            .spawn(move || {
                let res = auto_crop_media_to_asset(&path, fmt, 8, 4, quality)
                    .map_err(|e| format!("{e:#}"));
                let _ = tx.send(res);
            })
            .ok();
    }

    fn start_matting(&mut self) {
        let input_path = PathBuf::from(self.input_path.trim());
        if !input_path.is_file() {
            self.status = Some((true, "Сначала выберите исходный медиафайл".to_string()));
            return;
        }

        let (model_path, birefnet_plan_path, birefnet_weights_path) = match self.engine {
            SegmentationEngine::BiRefNetCuda => {
                let Some(artifacts) = self.resolve_birefnet_artifacts() else {
                    self.status = Some((
                        true,
                        "Не найдены graph_plan.json и weights_fp16.bin для BiRefNet-ToonOut"
                            .to_string(),
                    ));
                    return;
                };
                if let Ok(mut mgr) = self.session_mgr.lock() {
                    if mgr.is_loaded() {
                        mgr.unload();
                    }
                }
                (
                    PathBuf::new(),
                    artifacts.plan_path,
                    artifacts.weights_path,
                )
            }
            SegmentationEngine::IsNetAnimeWgpu => {
                let model_path = PathBuf::from(self.model_path.trim());
                if !model_path.is_file() {
                    self.status = Some((
                        true,
                        "Сначала выберите файл весов Burn (.bpk)".to_string(),
                    ));
                    return;
                }
                if self.birefnet_mgr.is_loaded() {
                    self.birefnet_mgr.unload();
                }
                (model_path, PathBuf::new(), PathBuf::new())
            }
        };

        self.cancel_token.store(false, Ordering::Relaxed);
        self.encoded_result = None;
        self.frames_done = 0;
        self.total_hint = None;
        self.frames_fps = 0.0;
        self.eta_secs = None;
        self.progress_text = match self.engine {
            SegmentationEngine::BiRefNetCuda => {
                if self.birefnet_mgr.is_loaded() {
                    "Запуск потокового конвейера BiRefNet CUDA...".to_string()
                } else {
                    "Lazy Load BiRefNet VRAM (~1.95 GB) + запуск конвейера...".to_string()
                }
            }
            SegmentationEngine::IsNetAnimeWgpu => "Инициализация Burn GPU...".to_string(),
        };
        self.status = None;

        let cfg = MattingConfig {
            input_path,
            engine: self.engine,
            model_path,
            birefnet_plan_path,
            birefnet_weights_path,
            model_kind: self.model_kind,
            resolution: self.inference_resolution,
            batch_size: self.batch_size.clamp(1, 8),
            output_format: self.output_format,
            params: self.matting_params,
            auto_crop: self.auto_crop,
            webp_quality: self.webp_quality,
        };
        let rx = start_matting_job_with_birefnet(
            cfg,
            Arc::clone(&self.session_mgr),
            self.birefnet_mgr.clone(),
            Arc::clone(&self.cancel_token),
        );
        self.job_rx = Some(rx);
    }

    /// Draw the Asset Prep & AI Studio tab.
    /// Returns `Some(pack_path)` when a `.mdaa` pack was modified on disk and should reload.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        lang: Lang,
        target_format: wgpu::TextureFormat,
        current_pack_path: Option<&Path>,
        mut runtime: Option<&mut PackRuntime>,
        overlay_assets: Option<&[Option<OverlayAssetFrames>]>,
    ) -> Option<PathBuf> {
        let mut reload_pack: Option<PathBuf> = None;

        if self.target_pack_path.is_empty() {
            if let Some(p) = current_pack_path {
                self.target_pack_path = p.to_string_lossy().into_owned();
            }
        }
        if let Some(rt) = runtime.as_ref() {
            if self.selected_track >= rt.tracks.len() {
                self.selected_track = 0;
            }
        }

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.columns(2, |cols| {
                    self.left_controls_ui(
                        &mut cols[0],
                        lang,
                        current_pack_path,
                        runtime.as_deref_mut(),
                        &mut reload_pack,
                    );
                    self.right_preview_and_chroma_ui(
                        &mut cols[1],
                        lang,
                        target_format,
                        current_pack_path,
                        runtime,
                        overlay_assets,
                        &mut reload_pack,
                    );
                });
            });

        reload_pack
    }

    fn left_controls_ui(
        &mut self,
        ui: &mut egui::Ui,
        lang: Lang,
        current_pack_path: Option<&Path>,
        runtime: Option<&mut PackRuntime>,
        reload_pack: &mut Option<PathBuf>,
    ) {
        let busy = self.is_busy();
        if self.birefnet_mgr.is_loaded() {
            ui.ctx().request_repaint_after(Duration::from_secs(1));
        }

        ui.group(|ui| {
            ui.label(RichText::new(tr(lang, TextKey::AiSection1Title)).strong());
            ui.horizontal(|ui| {
                ui.label(tr(lang, TextKey::AiFileLabel));
                ui.add(
                    egui::TextEdit::singleline(&mut self.input_path)
                        .desired_width(220.0)
                        .hint_text("PNG / GIF / APNG / WebP / MP4 / WebM"),
                );
                if ui.button(tr(lang, TextKey::ChooseBtn)).clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter(
                            "Media",
                            &["png", "jpg", "jpeg", "gif", "apng", "webp", "mof", "mp4", "webm", "mov"],
                        )
                        .add_filter("All files", &["*"])
                        .pick_file()
                    {
                        self.set_input_file(p);
                    }
                }
            });

            if let Some(total) = self.preview_cache.as_ref().and_then(|c| c.total_frames) {
                if total > 1 {
                    let max_idx = total - 1;
                    ui.horizontal(|ui| {
                        let resp = ui
                            .add(
                                egui::Slider::new(&mut self.preview_frame_idx, 0..=max_idx)
                                    .text(tr(lang, TextKey::PreviewFrameSlider)),
                            )
                            .on_hover_text(tr(lang, TextKey::PreviewFrameHover));
                        let trigger = resp.drag_stopped()
                            || (resp.changed() && !resp.dragged());
                        if trigger {
                            let p = PathBuf::from(self.input_path.trim());
                            if p.is_file() {
                                self.start_preview_decode(p, self.preview_frame_idx, false);
                            }
                        }
                    });
                }
            }

            ui.horizontal(|ui| {
                ui.label(tr(lang, TextKey::AiEngineLabel));
                let prev_engine = self.engine;
                egui::ComboBox::from_id_salt("ai_segmentation_engine")
                    .selected_text(self.engine.label())
                    .show_ui(ui, |ui| {
                        for eng in [
                            SegmentationEngine::BiRefNetCuda,
                            SegmentationEngine::IsNetAnimeWgpu,
                        ] {
                            let compiled = eng.is_compiled();
                            let resp = ui
                                .add_enabled_ui(compiled, |ui| {
                                    ui.selectable_label(self.engine == eng, eng.label())
                                })
                                .inner;
                            if !compiled {
                                resp.on_disabled_hover_text(tr(
                                    lang,
                                    TextKey::AiCudaFeatureDisabled,
                                ));
                            } else if resp.clicked() {
                                self.engine = eng;
                            }
                        }
                    });
                if self.engine != prev_engine
                    && self.preview_cache.is_some()
                    && self.has_active_engine_weights()
                {
                    self.start_single_frame_infer();
                }
            });

            match self.engine {
                SegmentationEngine::BiRefNetCuda => {
                    if !self.birefnet_cuda_available {
                        ui.label(
                            RichText::new(tr(lang, TextKey::AiCudaNotDetected))
                                .small()
                                .color(AMBER),
                        );
                    }
                    ui.horizontal(|ui| {
                        ui.label("BiRefNet AOT:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.birefnet_path)
                                .desired_width(175.0)
                                .hint_text(tr(lang, TextKey::AiBirefnetHint)),
                        );
                        if ui.button(tr(lang, TextKey::ChooseBtn)).clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter("BiRefNet FP16 weights / plan", &["bin", "json"])
                                .add_filter("All files", &["*"])
                                .pick_file()
                            {
                                self.birefnet_path = p.to_string_lossy().into_owned();
                                if self.preview_cache.is_some()
                                    && self.has_active_engine_weights()
                                {
                                    self.start_single_frame_infer();
                                }
                            }
                        }
                        if ui
                            .button("Auto")
                            .on_hover_text(tr(lang, TextKey::AiBirefnetAutoHover))
                            .clicked()
                        {
                            match detect_birefnet_artifacts(None) {
                                Some(arts) => {
                                    let s = arts
                                        .plan_path
                                        .parent()
                                        .unwrap_or(&arts.weights_path)
                                        .to_string_lossy()
                                        .into_owned();
                                    self.status = Some((
                                        false,
                                        format!(
                                            "{}: {s}",
                                            lang.pick(
                                                "Found BiRefNet artifacts",
                                                "Найдены артефакты BiRefNet"
                                            )
                                        ),
                                    ));
                                    self.birefnet_path = s;
                                    if self.preview_cache.is_some() {
                                        self.start_single_frame_infer();
                                    }
                                }
                                None => {
                                    self.status = Some((
                                        true,
                                        lang.pick(
                                            "graph_plan.json and weights_fp16.bin not found",
                                            "Файлы graph_plan.json и weights_fp16.bin не найдены",
                                        )
                                        .to_string(),
                                    ));
                                }
                            }
                        }
                    });
                    ui.label(
                        RichText::new(tr(lang, TextKey::AiBirefnetDesc))
                            .small()
                            .color(DIM),
                    );
                }
                SegmentationEngine::IsNetAnimeWgpu => {
                    ui.horizontal(|ui| {
                        ui.label(tr(lang, TextKey::AiWeightsLabel));
                        ui.add(
                            egui::TextEdit::singleline(&mut self.model_path)
                                .desired_width(180.0)
                                .hint_text("isnet-anime_1024.bpk"),
                        );
                        if ui.button(tr(lang, TextKey::ChooseBtn)).clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter("Burnpack weights", &["bpk"])
                                .add_filter("All files", &["*"])
                                .pick_file()
                            {
                                self.model_path = p.to_string_lossy().into_owned();
                                if self.preview_cache.is_some() {
                                    self.start_single_frame_infer();
                                }
                            }
                        }
                        if ui
                            .button("Auto")
                            .on_hover_text(tr(lang, TextKey::AiBurnAutoHover))
                            .clicked()
                        {
                            match anima_ai::detect_model_weights(None) {
                                Some(p) => {
                                    let s = p.to_string_lossy().into_owned();
                                    self.status = Some((
                                        false,
                                        format!(
                                            "{}: {s}",
                                            lang.pick("Found Burn weights", "Найдены веса Burn")
                                        ),
                                    ));
                                    self.model_path = s;
                                    if self.preview_cache.is_some() {
                                        self.start_single_frame_infer();
                                    }
                                }
                                None => {
                                    self.status = Some((
                                        true,
                                        lang.pick(
                                            "isnet-anime_1024.bpk not found next to executable",
                                            "Файл isnet-anime_1024.bpk не найден рядом с программой",
                                        )
                                        .to_string(),
                                    ));
                                }
                            }
                        }
                    });

                    ui.label(
                        RichText::new(tr(lang, TextKey::AiBurnDesc))
                            .small()
                            .color(DIM),
                    );

                    ui.horizontal(|ui| {
                        ui.label(tr(lang, TextKey::AiGridLabel));
                        let mut changed_res = false;
                        changed_res |= ui
                            .radio_value(
                                &mut self.inference_resolution,
                                InferenceResolution::Fast512,
                                tr(lang, TextKey::AiGridFast512),
                            )
                            .changed();
                        changed_res |= ui
                            .radio_value(
                                &mut self.inference_resolution,
                                InferenceResolution::Detailed1024,
                                tr(lang, TextKey::AiGridDetailed1024),
                            )
                            .changed();
                        if changed_res && self.preview_cache.is_some() {
                            self.start_single_frame_infer();
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.label(tr(lang, TextKey::AiBatchLabel));
                        ui.add(
                            egui::Slider::new(&mut self.batch_size, 1..=8)
                                .suffix(lang.pick(" f.", " к.")),
                        );
                    })
                    .response
                    .on_hover_text(tr(lang, TextKey::AiBatchHover));
                }
            }

            let (burn_loaded, provider, active_backend, burn_diag) = self
                .session_mgr
                .lock()
                .map(|m| {
                    let diag = if m.ep_diagnostics().is_empty() {
                        lang.pick(
                            "Burn session not initialized yet",
                            "Burn сессия ещё не инициализирована",
                        )
                        .to_string()
                    } else {
                        m.ep_diagnostics().join("\n")
                    };
                    (
                        m.is_loaded(),
                        m.provider_summary().to_string(),
                        m.active_backend(),
                        diag,
                    )
                })
                .unwrap_or((
                    false,
                    "unavailable".to_string(),
                    ExecutionBackend::None,
                    "Session manager unavailable".to_string(),
                ));

            let birefnet_loaded = self.birefnet_mgr.is_loaded();
            let birefnet_vram_bytes = self.birefnet_mgr.vram_bytes();
            let birefnet_idle_rem = self.birefnet_mgr.idle_remaining_secs();
            let birefnet_summary = self.birefnet_mgr.summary();
            let birefnet_diag = {
                let d = self.birefnet_mgr.diagnostics();
                if d.is_empty() {
                    lang.pick(
                        "BiRefNet CUDA AOT not loaded yet (Lazy Load on first preview/render)",
                        "BiRefNet CUDA AOT ещё не загружен (Lazy Load при первом превью/рендере)",
                    )
                    .to_string()
                } else {
                    d.join("\n")
                }
            };

            let any_loaded = birefnet_loaded || burn_loaded;
            let (vram_text, vram_color, runtime_text, diag_tooltip) = if birefnet_loaded {
                let gib = birefnet_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                let idle_suffix = match (busy, birefnet_idle_rem) {
                    (false, Some(sec)) => match lang {
                        Lang::En => format!(" (auto-unload in {sec}s)"),
                        Lang::Ru => format!(" (автовыгрузка через {sec}с)"),
                    },
                    _ => String::new(),
                };
                (
                    match lang {
                        Lang::En => format!("VRAM: Active ~{gib:.2} GB{idle_suffix}"),
                        Lang::Ru => format!("VRAM: Активно ~{gib:.2} ГБ{idle_suffix}"),
                    },
                    GREEN,
                    birefnet_summary,
                    birefnet_diag,
                )
            } else if burn_loaded {
                (
                    match lang {
                        Lang::En => format!("VRAM: Active ({})", active_backend.label()),
                        Lang::Ru => format!("VRAM: Активно ({})", active_backend.label()),
                    },
                    if active_backend == ExecutionBackend::Cpu {
                        AMBER
                    } else {
                        GREEN
                    },
                    provider,
                    burn_diag,
                )
            } else {
                let runtime_line = match self.engine {
                    SegmentationEngine::BiRefNetCuda => birefnet_summary,
                    SegmentationEngine::IsNetAnimeWgpu => provider,
                };
                let tooltip = match self.engine {
                    SegmentationEngine::BiRefNetCuda => birefnet_diag,
                    SegmentationEngine::IsNetAnimeWgpu => burn_diag,
                };
                (
                    tr(lang, TextKey::AiVramFree).to_string(),
                    DIM,
                    runtime_line,
                    tooltip,
                )
            };

            ui.horizontal(|ui| {
                ui.label(RichText::new(vram_text).strong().color(vram_color))
                    .on_hover_text(&diag_tooltip);
                if ui
                    .add_enabled(any_loaded && !busy, egui::Button::new(tr(lang, TextKey::AiUnloadVram)))
                    .on_hover_text(tr(lang, TextKey::AiUnloadVramHover))
                    .clicked()
                {
                    self.unload_vram();
                }
            });
            ui.label(
                RichText::new(format!("Runtime: {runtime_text}"))
                    .small()
                    .color(if any_loaded { GREEN } else { DIM }),
            )
            .on_hover_text(&diag_tooltip);
        });

        ui.add_space(6.0);
        ui.group(|ui| {
            ui.label(RichText::new(tr(lang, TextKey::AiSection2Title)).strong());

            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(tr(lang, TextKey::AiPresetsLabel)).small().color(DIM));
                for preset in [
                    MattingPreset::AnimeCrisp,
                    MattingPreset::SoftHair,
                    MattingPreset::AggressiveClean,
                ] {
                    if ui.small_button(preset.label(lang)).clicked() {
                        self.matting_params = preset.params();
                        self.reapply_preview_postprocess(ui.ctx());
                    }
                }
            });

            let mut params_changed = false;

            params_changed |= ui
                .add(
                    egui::Slider::new(&mut self.matting_params.threshold, 0.10..=0.90)
                        .step_by(0.01)
                        .text(tr(lang, TextKey::AiThresholdSlider)),
                )
                .on_hover_text(tr(lang, TextKey::AiThresholdHover))
                .changed();

            params_changed |= ui
                .add(
                    egui::Slider::new(&mut self.matting_params.feather, 0.00..=0.50)
                        .step_by(0.01)
                        .text(tr(lang, TextKey::AiFeatherSlider)),
                )
                .on_hover_text(tr(lang, TextKey::AiFeatherHover))
                .changed();

            let (low, high) = self.matting_params.smoothstep_bounds();
            ui.label(
                RichText::new(format!("smoothstep: low={low:.2}  high={high:.2}"))
                    .small()
                    .color(DIM),
            );

            params_changed |= ui
                .add(
                    egui::Slider::new(&mut self.matting_params.edge_shrink_px, 0.0..=5.0)
                        .step_by(0.1)
                        .text(tr(lang, TextKey::AiEdgeShrinkSlider)),
                )
                .on_hover_text(tr(lang, TextKey::AiEdgeShrinkHover))
                .changed();

            params_changed |= ui
                .checkbox(
                    &mut self.matting_params.decontaminate,
                    tr(lang, TextKey::AiDecontaminateCheck),
                )
                .on_hover_text(tr(lang, TextKey::AiDecontaminateHover))
                .changed();

            ui.add(
                egui::Slider::new(&mut self.matting_params.temporal_ema, 0.0..=0.95)
                    .step_by(0.05)
                    .text(tr(lang, TextKey::AiTemporalEmaSlider)),
            )
            .on_hover_text(tr(lang, TextKey::AiTemporalEmaHover));

            if params_changed {
                self.reapply_preview_postprocess(ui.ctx());
            }

            ui.separator();
            ui.horizontal(|ui| {
                ui.label(tr(lang, TextKey::AiOutputFormatLabel));
                let prev_fmt = self.output_format;
                ui.radio_value(&mut self.output_format, OutputFormat::AnimatedWebP, "Animated WebP");
                ui.radio_value(&mut self.output_format, OutputFormat::WebmVp9, "WebM VP9 (yuva420p)");
                if self.output_format != prev_fmt {
                    self.entry_path = sync_entry_extension(&self.entry_path, self.output_format);
                }
            });
            ui.checkbox(&mut self.auto_crop, tr(lang, TextKey::AiAutoCropCheck));
            if self.output_format == OutputFormat::AnimatedWebP {
                ui.add(
                    egui::Slider::new(&mut self.webp_quality, 50.0..=100.0)
                        .text(tr(lang, TextKey::AiWebpQualitySlider)),
                );
            }

            ui.horizontal(|ui| {
                let has_cache = self.preview_cache.is_some();
                if ui
                    .add_enabled(!busy && has_cache, egui::Button::new(tr(lang, TextKey::AiUpdateMaskBtn)))
                    .on_hover_text(tr(lang, TextKey::AiUpdateMaskHover))
                    .clicked()
                {
                    self.start_single_frame_infer();
                }
                if ui
                    .add_enabled(!busy, egui::Button::new(tr(lang, TextKey::AiApplyAllBtn)))
                    .on_hover_text(tr(lang, TextKey::AiApplyAllHover))
                    .clicked()
                {
                    self.start_matting();
                }
                if ui
                    .add_enabled(!busy, egui::Button::new(tr(lang, TextKey::AiAutoCropOnlyBtn)))
                    .on_hover_text(tr(lang, TextKey::AiAutoCropOnlyHover))
                    .clicked()
                {
                    let p = PathBuf::from(self.input_path.trim());
                    if p.is_file() {
                        self.start_auto_crop_only(p);
                    } else {
                        self.status = Some((true, tr(lang, TextKey::AiSelectSourceErr).to_string()));
                    }
                }
                if ui
                    .add_enabled(self.job_rx.is_some(), egui::Button::new(tr(lang, TextKey::Cancel)))
                    .clicked()
                {
                    self.cancel_token.store(true, Ordering::Relaxed);
                }
            });

            if self.job_rx.is_some() || self.frames_done > 0 {
                let frac = match self.total_hint {
                    Some(n) if n > 0 => (self.frames_done as f32 / n as f32).clamp(0.0, 1.0),
                    _ => {
                        if self.job_rx.is_some() {
                            0.0
                        } else {
                            1.0
                        }
                    }
                };
                ui.add(
                    egui::ProgressBar::new(frac)
                        .text(self.progress_text.as_str())
                        .animate(self.job_rx.is_some()),
                );
            } else {
                ui.label(RichText::new(&self.progress_text).small().color(AMBER));
            }
        });

        ui.add_space(6.0);
        ui.group(|ui| {
            ui.label(RichText::new(tr(lang, TextKey::AiSection3Title)).strong());
            ui.horizontal(|ui| {
                ui.label(tr(lang, TextKey::AiPackMdaaLabel));
                ui.add(
                    egui::TextEdit::singleline(&mut self.target_pack_path)
                        .desired_width(190.0)
                        .hint_text(tr(lang, TextKey::AiPackMdaaHint)),
                );
                if ui.button(tr(lang, TextKey::AiOpenBtn)).clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("Anima pack (*.mdaa, *.zip)", &["mdaa", "zip"])
                        .pick_file()
                    {
                        self.target_pack_path = p.to_string_lossy().into_owned();
                    }
                }
                if ui.button(tr(lang, TextKey::AiNewBtn)).clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("Anima pack (*.mdaa)", &["mdaa"])
                        .set_file_name("ai_pack.mdaa")
                        .save_file()
                    {
                        self.target_pack_path = p.to_string_lossy().into_owned();
                    }
                }
            });
            if let Some(cur) = current_pack_path {
                if ui.small_button(tr(lang, TextKey::AiUseOpenPackBtn)).clicked() {
                    self.target_pack_path = cur.to_string_lossy().into_owned();
                }
            }

            ui.horizontal(|ui| {
                ui.label(tr(lang, TextKey::AiInternalPathLabel));
                ui.add(egui::TextEdit::singleline(&mut self.entry_path).desired_width(170.0));
                ui.label(tr(lang, TextKey::AiNameLabel));
                ui.add(egui::TextEdit::singleline(&mut self.track_name).desired_width(100.0));
            });

            let track_labels: Vec<String> = runtime
                .as_ref()
                .map(|rt| {
                    rt.tracks
                        .iter()
                        .enumerate()
                        .map(|(i, t)| format!("#{i} {}", t.name))
                        .collect()
                })
                .unwrap_or_default();

            ui.horizontal(|ui| {
                ui.label(tr(lang, TextKey::AiTrackLabel));
                let selected_text = match self.replace_track {
                    None => tr(lang, TextKey::AiAddNewTrack).to_string(),
                    Some(idx) => track_labels
                        .get(idx)
                        .cloned()
                        .unwrap_or_else(|| {
                            format!(
                                "{} #{idx}",
                                lang.pick("Replace track", "Заменить трек")
                            )
                        }),
                };
                egui::ComboBox::from_id_salt("ai_save_target_track")
                    .selected_text(selected_text)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.replace_track,
                            None,
                            tr(lang, TextKey::AiAddNewTrack),
                        );
                        for (i, label) in track_labels.iter().enumerate() {
                            ui.selectable_value(
                                &mut self.replace_track,
                                Some(i),
                                format!("{} {label}", lang.pick("Replace", "Заменить")),
                            );
                        }
                    });
            });

            ui.horizontal(|ui| {
                ui.checkbox(&mut self.interactive, "Interactive");
                ui.checkbox(&mut self.draggable, "Draggable");
                ui.checkbox(&mut self.start_visible, "Start visible");
            });

            let ready_label = match &self.encoded_result {
                Some(asset) => match lang {
                    Lang::En => format!(
                        "Ready to save: {} ({}×{}, {} frames, {} KB)",
                        asset.format.extension(),
                        asset.width,
                        asset.height,
                        asset.frame_count,
                        asset.bytes.len() / 1024
                    ),
                    Lang::Ru => format!(
                        "Готово к сохранению: {} ({}×{}, {} кадров, {} КБ)",
                        asset.format.extension(),
                        asset.width,
                        asset.height,
                        asset.frame_count,
                        asset.bytes.len() / 1024
                    ),
                },
                None => tr(lang, TextKey::AiNotEncodedYet).to_string(),
            };
            ui.label(RichText::new(ready_label).small().color(DIM));

            if ui
                .add_enabled(
                    self.encoded_result.is_some() && !self.target_pack_path.trim().is_empty(),
                    egui::Button::new(tr(lang, TextKey::AiSaveMdaaReloadBtn)),
                )
                .clicked()
            {
                if let Some(asset) = self.encoded_result.as_ref() {
                    let entry = sync_entry_extension(&self.entry_path, asset.format);
                    self.entry_path = entry.clone();
                    let pack_path = PathBuf::from(self.target_pack_path.trim());
                    let spec = PackAssetInsert {
                        entry_path: entry,
                        replace_track_index: self.replace_track,
                        track_name: self.track_name.clone(),
                        interactive: self.interactive,
                        draggable: self.draggable,
                        start_visible: self.start_visible,
                    };
                    match save_asset_into_mdaa(&pack_path, &spec, &asset.bytes) {
                        Ok(saved) => {
                            self.status = Some((
                                false,
                                format!(
                                    "{} {} ({})",
                                    lang.pick("Saved to", "Сохранено в"),
                                    saved.display(),
                                    spec.entry_path
                                ),
                            ));
                            *reload_pack = Some(saved);
                        }
                        Err(err) => {
                            self.status = Some((
                                true,
                                format!(
                                    "{}: {err:#}",
                                    lang.pick("Save error", "Ошибка сохранения")
                                ),
                            ));
                        }
                    }
                }
            }

            if let Some((is_err, msg)) = &self.status {
                ui.colored_label(if *is_err { RED } else { GREEN }, msg);
            }
        });
    }

    fn right_preview_and_chroma_ui(
        &mut self,
        ui: &mut egui::Ui,
        lang: Lang,
        target_format: wgpu::TextureFormat,
        current_pack_path: Option<&Path>,
        runtime: Option<&mut PackRuntime>,
        overlay_assets: Option<&[Option<OverlayAssetFrames>]>,
        reload_pack: &mut Option<PathBuf>,
    ) {
        ui.group(|ui| {
            ui.label(RichText::new(tr(lang, TextKey::AiChromaTitle)).strong());

            if let Some(rt) = runtime.as_ref() {
                if !rt.tracks.is_empty() {
                    ui.horizontal(|ui| {
                        ui.label(tr(lang, TextKey::AiPackTrackLabel));
                        let current_label = rt
                            .tracks
                            .get(self.selected_track)
                            .map(|t| format!("#{} {}", self.selected_track, t.name))
                            .unwrap_or_default();
                        egui::ComboBox::from_id_salt("ai_chroma_track_pick")
                            .selected_text(current_label)
                            .show_ui(ui, |ui| {
                                for (i, t) in rt.tracks.iter().enumerate() {
                                    ui.selectable_value(
                                        &mut self.selected_track,
                                        i,
                                        format!("#{i} {}", t.name),
                                    );
                                }
                            });

                        if ui.button(tr(lang, TextKey::AiLoadTrackFrameBtn)).clicked() {
                            if let Some(ov) = overlay_assets
                                .and_then(|list| list.get(self.selected_track))
                                .and_then(|opt| opt.as_ref())
                                .and_then(|frames| frames.frame(0))
                            {
                                if let Some(rgba) = ov.decompress_rgba() {
                                    let rgba: Arc<[u8]> = Arc::from(rgba);
                                    self.reset_preview_view();
                                    let ctx = ui.ctx().clone();
                                    self.preview_cache = Some(PreviewCache {
                                        frame_index: 0,
                                        total_frames: None,
                                        w: ov.w,
                                        h: ov.h,
                                        original_rgba: Arc::clone(&rgba),
                                        raw_mask: None,
                                        masked_rgba: None,
                                    });
                                    self.set_preview_display(&ctx, ov.w, ov.h, rgba);
                                }
                            }
                            if let Some(ck) = rt
                                .tracks
                                .get(self.selected_track)
                                .and_then(|t| t.chroma_key)
                            {
                                self.chroma = ck;
                            }
                        }
                    });
                }
            }

            ui.horizontal(|ui| {
                ui.checkbox(&mut self.chroma.enabled, tr(lang, TextKey::AiEnableChromaCheck));
                ui.label(tr(lang, TextKey::AiKeyColorLabel));
                ui.color_edit_button_rgb(&mut self.chroma.color);
                if ui
                    .selectable_label(self.eyedropper, tr(lang, TextKey::AiEyedropperBtn))
                    .on_hover_text(tr(lang, TextKey::AiEyedropperHover))
                    .clicked()
                {
                    self.eyedropper = !self.eyedropper;
                }
            });

            ui.add(
                egui::Slider::new(&mut self.chroma.similarity, 0.01..=0.65)
                    .text(tr(lang, TextKey::AiSimilaritySlider)),
            );
            ui.add(
                egui::Slider::new(&mut self.chroma.smoothness, 0.01..=0.50)
                    .text(tr(lang, TextKey::AiSmoothnessSlider)),
            );
            ui.add(
                egui::Slider::new(&mut self.chroma.despill, 0.0..=1.0)
                    .text(tr(lang, TextKey::AiDespillSlider)),
            );

            if let Some(rt) = runtime {
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            self.selected_track < rt.tracks.len(),
                            egui::Button::new(tr(lang, TextKey::AiApplyLiveTrackBtn)),
                        )
                        .clicked()
                    {
                        if let Some(tr_item) = rt.tracks.get_mut(self.selected_track) {
                            tr_item.chroma_key = Some(self.chroma);
                            self.status = Some((
                                false,
                                format!(
                                    "{} #{}",
                                    lang.pick(
                                        "Applied Chroma Key live to track",
                                        "Chroma Key применён к треку"
                                    ),
                                    self.selected_track
                                ),
                            ));
                        }
                    }

                    if ui
                        .add_enabled(
                            current_pack_path.is_some() && self.selected_track < rt.tracks.len(),
                            egui::Button::new(tr(lang, TextKey::AiSaveChromaMdaaBtn)),
                        )
                        .clicked()
                    {
                        if let Some(pack_path) = current_pack_path {
                            let patch = self.chroma.enabled.then_some(ChromaKeyPatch {
                                enabled: self.chroma.enabled,
                                color: self.chroma.color,
                                similarity: self.chroma.similarity,
                                smoothness: self.chroma.smoothness,
                                despill: self.chroma.despill,
                            });
                            match save_track_chroma_key_into_mdaa(
                                pack_path,
                                self.selected_track,
                                patch.as_ref(),
                            ) {
                                Ok(saved) => {
                                    self.status = Some((
                                        false,
                                        format!(
                                            "{} #{} -> {}",
                                            lang.pick(
                                                "Saved chroma_key for track",
                                                "Chroma Key сохранён для трека"
                                            ),
                                            self.selected_track,
                                            saved.display()
                                        ),
                                    ));
                                    *reload_pack = Some(saved);
                                }
                                Err(err) => {
                                    self.status = Some((
                                        true,
                                        format!(
                                            "{}: {err:#}",
                                            lang.pick(
                                                "Save chroma failed",
                                                "Ошибка сохранения Chroma Key"
                                            )
                                        ),
                                    ));
                                }
                            }
                        }
                    }
                });
            }

            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .small_button("−")
                    .on_hover_text(tr(lang, TextKey::AiZoomOutHover))
                    .clicked()
                {
                    self.preview_zoom = (self.preview_zoom / 1.25).clamp(0.25, 16.0);
                }
                ui.add(
                    egui::DragValue::new(&mut self.preview_zoom)
                        .range(0.25..=16.0)
                        .speed(0.05)
                        .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
                );
                if ui
                    .small_button("+")
                    .on_hover_text(tr(lang, TextKey::AiZoomInHover))
                    .clicked()
                {
                    self.preview_zoom = (self.preview_zoom * 1.25).clamp(0.25, 16.0);
                }
                if ui
                    .small_button("Fit")
                    .on_hover_text(tr(lang, TextKey::AiFitHover))
                    .clicked()
                {
                    self.reset_preview_view();
                }

                ui.separator();
                ui.label(RichText::new(tr(lang, TextKey::AiBgLabel)).small().color(DIM));
                for bg in [
                    PreviewBackground::Checkerboard,
                    PreviewBackground::Black,
                    PreviewBackground::White,
                    PreviewBackground::Green,
                ] {
                    ui.selectable_value(&mut self.preview_bg, bg, bg.label(lang));
                }

                ui.separator();
                let hold_btn = ui
                    .button(tr(lang, TextKey::AiBeforeAfterBtn))
                    .on_hover_text(tr(lang, TextKey::AiBeforeAfterHover));
                self.compare_hold_before = hold_btn.is_pointer_button_down_on();
                ui.checkbox(&mut self.compare_toggle_before, tr(lang, TextKey::AiOriginalCheck));
            });

            let show_original = self.compare_hold_before || self.compare_toggle_before;
            let active_display: Option<(u32, u32, Arc<[u8]>)> = if show_original {
                self.preview_cache
                    .as_ref()
                    .map(|c| (c.w, c.h, Arc::clone(&c.original_rgba)))
                    .or_else(|| self.preview_rgba.clone())
            } else {
                self.preview_rgba.clone()
            };

            let avail_w = ui.available_width().max(240.0);
            let box_size = Vec2::new(avail_w, (avail_w * 0.72).clamp(220.0, 440.0));
            let (canvas, response) = ui.allocate_exact_size(box_size, Sense::click_and_drag());
            let painter = ui.painter_at(canvas);
            paint_preview_background(&painter, canvas, self.preview_bg);
            painter.rect_stroke(
                canvas,
                4.0,
                Stroke::new(1.0, Color32::from_rgb(55, 61, 76)),
                StrokeKind::Inside,
            );

            if response.hovered() {
                let mut scroll_y = 0.0f32;
                let mut zoom_delta = 1.0f32;
                let mut pointer_pos = canvas.center();
                ui.ctx().input_mut(|i| {
                    scroll_y = i.smooth_scroll_delta.y;
                    zoom_delta = i.zoom_delta();
                    if let Some(p) = i.pointer.hover_pos() {
                        pointer_pos = p;
                    }
                    if scroll_y.abs() > 0.01 {
                        i.smooth_scroll_delta = Vec2::ZERO;
                    }
                });
                let wheel_factor = if scroll_y.abs() > 0.01 {
                    (scroll_y * 0.0025).exp().clamp(0.5, 2.0)
                } else {
                    1.0
                };
                let factor = wheel_factor * zoom_delta;
                if (factor - 1.0).abs() > 0.001 {
                    let (z, pan) = apply_zoom_at_pointer(
                        canvas.center(),
                        pointer_pos,
                        self.preview_zoom,
                        (self.preview_zoom * factor).clamp(0.25, 16.0),
                        self.preview_pan,
                    );
                    self.preview_zoom = z;
                    self.preview_pan = pan;
                }
            }

            if response.dragged_by(egui::PointerButton::Middle)
                || response.dragged_by(egui::PointerButton::Secondary)
                || (!self.eyedropper && response.dragged_by(egui::PointerButton::Primary))
            {
                self.preview_pan += response.drag_delta();
            }
            if !self.eyedropper && response.double_clicked() {
                self.reset_preview_view();
            }

            if let Some((w, h, rgba)) = &active_display {
                let fit_scale = ((canvas.width() - 16.0) / (*w).max(1) as f32)
                    .min((canvas.height() - 16.0) / (*h).max(1) as f32)
                    .max(0.05);
                let scale = fit_scale * self.preview_zoom.clamp(0.25, 16.0);
                let sprite_rect = Rect::from_center_size(
                    canvas.center() + self.preview_pan,
                    Vec2::new(*w as f32 * scale, *h as f32 * scale),
                );

                let visible_rect = canvas.intersect(sprite_rect);
                if visible_rect.width() > 0.5 && visible_rect.height() > 0.5 {
                    if !show_original && !self.chroma.enabled {
                        if let Some(tex) = self.preview_texture.as_ref() {
                            painter.image(
                                tex.id(),
                                sprite_rect,
                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                Color32::WHITE,
                            );
                        }
                    } else {
                        let gen_offset = if show_original {
                            50_000
                        } else {
                            self.preview_gen
                        };
                        let ck = if show_original {
                            ChromaKeyCfg::default()
                        } else {
                            self.chroma
                        };
                        painter.add(egui_wgpu::Callback::new_paint_callback(
                            visible_rect,
                            ChromaSpriteCallback {
                                viewport_hash: 0xAE00_0000,
                                track_index: 0,
                                rect: sprite_rect,
                                frame_key: (u64::MAX - 100_000 + gen_offset, 0, 0),
                                w: *w,
                                h: *h,
                                rgba: Arc::clone(rgba),
                                opacity: 1.0,
                                chroma: ChromaKeyParams::from(&ck),
                                target_format,
                            },
                        ));
                    }
                }

                if show_original {
                    painter.text(
                        canvas.left_top() + Vec2::new(8.0, 6.0),
                        egui::Align2::LEFT_TOP,
                        tr(lang, TextKey::AiBeforeOverlay),
                        egui::FontId::proportional(12.0),
                        AMBER,
                    );
                }

                if self.eyedropper && response.clicked() {
                    if let Some(pos) = response.interact_pointer_pos() {
                        let nx = (pos.x - sprite_rect.left()) / sprite_rect.width().max(1.0);
                        let ny = (pos.y - sprite_rect.top()) / sprite_rect.height().max(1.0);
                        if let Some(rgb) = sample_rgba_rgb(rgba, *w, *h, nx, ny) {
                            self.chroma.color = rgb;
                            self.chroma.enabled = true;
                            self.eyedropper = false;
                        }
                    }
                }
            } else {
                painter.text(
                    canvas.center(),
                    egui::Align2::CENTER_CENTER,
                    tr(lang, TextKey::AiPreviewEmptyCanvas),
                    egui::FontId::proportional(13.0),
                    DIM,
                );
            }
            ui.label(
                RichText::new(tr(lang, TextKey::AiPreviewControlsHint))
                    .small()
                    .color(DIM),
            );
        });
    }
}

pub fn apply_zoom_at_pointer(
    canvas_center: Pos2,
    pointer_pos: Pos2,
    old_zoom: f32,
    new_zoom: f32,
    old_pan: Vec2,
) -> (f32, Vec2) {
    let oz = old_zoom.max(0.01);
    let nz = new_zoom.clamp(0.25, 16.0);
    let ratio = nz / oz;
    let rel = pointer_pos - canvas_center - old_pan;
    let new_pan = pointer_pos - canvas_center - rel * ratio;
    (nz, new_pan)
}

pub fn sample_rgba_rgb(rgba: &[u8], w: u32, h: u32, norm_x: f32, norm_y: f32) -> Option<[f32; 3]> {
    if w == 0 || h == 0 || !(0.0..=1.0).contains(&norm_x) || !(0.0..=1.0).contains(&norm_y) {
        return None;
    }
    let px = ((norm_x * w as f32).floor() as u32).min(w - 1) as usize;
    let py = ((norm_y * h as f32).floor() as u32).min(h - 1) as usize;
    let off = (py * w as usize + px) * 4;
    if off + 3 >= rgba.len() {
        return None;
    }
    Some([
        rgba[off] as f32 / 255.0,
        rgba[off + 1] as f32 / 255.0,
        rgba[off + 2] as f32 / 255.0,
    ])
}

pub fn sync_entry_extension(entry: &str, fmt: OutputFormat) -> String {
    let trimmed = entry.trim();
    let base = trimmed
        .strip_suffix(".webp")
        .or_else(|| trimmed.strip_suffix(".webm"))
        .unwrap_or(trimmed);
    let stem = if base.is_empty() {
        "assets/ai_mascot"
    } else {
        base
    };
    format!("{stem}.{}", fmt.extension())
}

pub fn format_eta(secs: f64) -> String {
    let total = secs.max(0.0).round() as u64;
    let mins = total / 60;
    let rem_s = total % 60;
    if mins >= 60 {
        let hrs = mins / 60;
        let rem_m = mins % 60;
        format!("{hrs}ч {rem_m:02}м")
    } else if mins > 0 {
        format!("{mins}м {rem_s:02}с")
    } else {
        format!("{rem_s}с")
    }
}

pub fn format_progress_line(
    frames_done: usize,
    total_hint: Option<usize>,
    fps: f64,
    eta_secs: Option<f64>,
) -> String {
    let count_part = match total_hint {
        Some(n) => format!("Кадр {frames_done}/{n}"),
        None => format!("Кадр {frames_done}"),
    };
    let fps_part = if fps > 0.005 {
        format!("{fps:.2} fps")
    } else {
        "— fps".to_string()
    };
    match eta_secs {
        Some(eta) => format!("{count_part} · {fps_part} · ETA {}", format_eta(eta)),
        None => format!("{count_part} · {fps_part}"),
    }
}

fn paint_preview_background(painter: &egui::Painter, rect: Rect, bg: PreviewBackground) {
    match bg {
        PreviewBackground::Black => {
            painter.rect_filled(rect, 4.0, Color32::from_rgb(8, 9, 12));
        }
        PreviewBackground::White => {
            painter.rect_filled(rect, 4.0, Color32::from_rgb(242, 244, 248));
        }
        PreviewBackground::Green => {
            painter.rect_filled(rect, 4.0, Color32::from_rgb(0, 195, 60));
        }
        PreviewBackground::Checkerboard => {
            let c0 = Color32::from_rgb(24, 27, 34);
            let c1 = Color32::from_rgb(33, 37, 46);
            painter.rect_filled(rect, 4.0, c0);
            let step = 16.0;
            let mut row = 0;
            let mut y = rect.top();
            while y < rect.bottom() {
                let mut col = row % 2;
                let mut x = rect.left();
                while x < rect.right() {
                    if col % 2 == 1 {
                        let tile = Rect::from_min_max(
                            Pos2::new(x, y),
                            Pos2::new((x + step).min(rect.right()), (y + step).min(rect.bottom())),
                        );
                        painter.rect_filled(tile, 0.0, c1);
                    }
                    x += step;
                    col += 1;
                }
                y += step;
                row += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_rgba_rgb_reads_normalized_coordinates() {
        let rgba = vec![
            10, 20, 30, 255, 100, 200, 50, 255, // row 0
            0, 255, 0, 255, 255, 0, 128, 255, // row 1
        ];
        assert!(sample_rgba_rgb(&rgba, 2, 2, -0.1, 0.5).is_none());
        let p = sample_rgba_rgb(&rgba, 2, 2, 0.25, 0.75).unwrap();
        assert!((p[0] - 0.0).abs() < 1e-4);
        assert!((p[1] - 1.0).abs() < 1e-4);
        assert!((p[2] - 0.0).abs() < 1e-4);
    }

    #[test]
    fn sync_entry_extension_updates_suffix() {
        assert_eq!(
            sync_entry_extension("assets/pet.webp", OutputFormat::WebmVp9),
            "assets/pet.webm"
        );
        assert_eq!(
            sync_entry_extension("assets/pet.webm", OutputFormat::AnimatedWebP),
            "assets/pet.webp"
        );
    }

    #[test]
    fn zoom_at_pointer_keeps_cursor_anchor_fixed() {
        let center = Pos2::new(200.0, 200.0);
        let cursor = Pos2::new(260.0, 230.0);
        let (nz, npan) = apply_zoom_at_pointer(center, cursor, 1.0, 2.0, Vec2::ZERO);
        assert_eq!(nz, 2.0);
        assert!((npan.x - (-60.0)).abs() < 1e-4);
        assert!((npan.y - (-30.0)).abs() < 1e-4);
    }

    #[test]
    fn presets_provide_ordered_thresholds() {
        let soft = MattingPreset::SoftHair.params();
        let anime = MattingPreset::AnimeCrisp.params();
        let aggr = MattingPreset::AggressiveClean.params();
        assert!(soft.feather > anime.feather);
        assert!(aggr.edge_shrink_px > anime.edge_shrink_px);
        assert!(aggr.threshold > soft.threshold);
    }

    #[test]
    fn progress_formatting_shows_count_fps_and_eta() {
        assert_eq!(format_eta(5.2), "5с");
        assert_eq!(format_eta(75.0), "1м 15с");
        assert_eq!(
            format_progress_line(12, Some(60), 1.43, Some(33.6)),
            "Кадр 12/60 · 1.43 fps · ETA 34с"
        );
        assert_eq!(
            format_progress_line(4, None, 2.0, None),
            "Кадр 4 · 2.00 fps"
        );
    }
}
