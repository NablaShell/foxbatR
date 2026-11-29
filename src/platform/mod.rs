//! Platform overlay abstraction (`wgpu` + Wayland `wlr-layer-shell` on Linux,
//! Win32 DirectComposition flags on Windows, `egui_wgpu` viewport fallback elsewhere).

pub mod mask;
pub mod scheduler;
pub mod viewport_fallback;
#[cfg(target_os = "linux")]
pub mod wayland_layer;
pub mod wgpu_renderer;
#[cfg(target_os = "windows")]
pub mod windows_overlay;

use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui;

use crate::capture::MonitorInfo;
use crate::mdaa::{normalize_frame_delay_ms, ChromaKeyCfg, RawAsset};

use self::mask::{AlphaMask, DEFAULT_ALPHA_THRESHOLD, DEFAULT_MASK_BLOCK};
use self::scheduler::AnimTiming;
use self::viewport_fallback::ViewportFallbackBackend;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum OverlayLayer {
    #[default]
    Overlay,
    Top,
}

impl OverlayLayer {
    pub fn from_setting(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "top" => Self::Top,
            _ => Self::Overlay,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChromaKeyParams {
    pub enabled: bool,
    pub color: [f32; 3],
    pub similarity: f32,
    pub smoothness: f32,
    pub despill: f32,
}

impl From<&ChromaKeyCfg> for ChromaKeyParams {
    fn from(cfg: &ChromaKeyCfg) -> Self {
        Self {
            enabled: cfg.enabled,
            color: cfg.color,
            similarity: cfg.similarity.clamp(0.01, 1.0),
            smoothness: cfg.smoothness.clamp(0.001, 1.0),
            despill: cfg.despill.clamp(0.0, 1.0),
        }
    }
}

#[derive(Debug, Clone)]
pub struct OverlayFrameData {
    pub w: u32,
    pub h: u32,
    pub lz4_compressed: Arc<[u8]>,
    pub delay_ms: u32,
    pub mask: AlphaMask,
}

impl OverlayFrameData {
    pub fn from_rgba(w: u32, h: u32, rgba: &[u8], delay_ms: u32, mask: AlphaMask) -> Self {
        Self {
            w,
            h,
            lz4_compressed: Arc::from(lz4_flex::block::compress(rgba)),
            delay_ms,
            mask,
        }
    }

    pub fn expected_rgba_len(&self) -> usize {
        (self.w as usize)
            .saturating_mul(self.h as usize)
            .saturating_mul(4)
    }

    pub fn decompress_into(&self, dst: &mut Vec<u8>) -> bool {
        let expected = self.expected_rgba_len();
        if expected == 0 {
            dst.clear();
            return false;
        }
        dst.resize(expected, 0);
        matches!(
            lz4_flex::block::decompress_into(&self.lz4_compressed, dst),
            Ok(written) if written == expected
        )
    }

    pub fn decompress_rgba(&self) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        if self.decompress_into(&mut out) {
            Some(out)
        } else {
            None
        }
    }
}

#[derive(Default)]
struct OverlayTextureState {
    generation: u64,
    frame_idx: Option<usize>,
    texture: Option<egui::TextureHandle>,
    scratch_rgba: Vec<u8>,
}

type OverlayTextureCache = Arc<Mutex<OverlayTextureState>>;

/// Shared CPU frame + alpha-mask + single-texture `egui` cache for one asset.
#[derive(Clone)]
pub struct OverlayAssetFrames {
    pub frames: Vec<OverlayFrameData>,
    pub timing: AnimTiming,
    egui_textures: OverlayTextureCache,
}

impl OverlayAssetFrames {
    pub fn from_frames(frames: Vec<OverlayFrameData>) -> Self {
        let delays: Vec<u32> = frames
            .iter()
            .map(|f| normalize_frame_delay_ms(f.delay_ms))
            .collect();
        let timing = AnimTiming::from_delays(&delays);
        Self {
            frames,
            timing,
            egui_textures: Arc::new(Mutex::new(OverlayTextureState::default())),
        }
    }

    pub fn from_raw(raw: &RawAsset) -> Self {
        let mut scratch = Vec::new();
        let frames: Vec<OverlayFrameData> = raw
            .frames
            .iter()
            .map(|f| {
                let mask = if f.decompress_into(&mut scratch).is_ok() {
                    AlphaMask::from_rgba(
                        f.w,
                        f.h,
                        &scratch,
                        DEFAULT_ALPHA_THRESHOLD,
                        DEFAULT_MASK_BLOCK,
                    )
                } else {
                    AlphaMask::from_rgba(f.w, f.h, &[], DEFAULT_ALPHA_THRESHOLD, DEFAULT_MASK_BLOCK)
                };
                OverlayFrameData {
                    w: f.w,
                    h: f.h,
                    lz4_compressed: Arc::from(f.lz4_compressed.as_slice()),
                    delay_ms: normalize_frame_delay_ms(f.delay_ms),
                    mask,
                }
            })
            .collect();
        Self::from_frames(frames)
    }

    pub fn frame(&self, index: usize) -> Option<&OverlayFrameData> {
        self.frames.get(index).or_else(|| self.frames.last())
    }

    pub fn egui_texture(
        &self,
        ctx: &egui::Context,
        generation: u64,
        asset_idx: usize,
        frame_idx: usize,
    ) -> Option<egui::TextureHandle> {
        if self.frames.is_empty() {
            return None;
        }
        let fi = frame_idx.min(self.frames.len() - 1);
        let mut state = self.egui_textures.lock().ok()?;
        if state.generation == generation && state.frame_idx == Some(fi) {
            if let Some(tex) = &state.texture {
                return Some(tex.clone());
            }
        }
        let frame = &self.frames[fi];
        let w = frame.w as usize;
        let h = frame.h as usize;
        if w == 0 || h == 0 {
            return None;
        }
        let expected = w * h * 4;
        let state_ref = &mut *state;
        if !frame.decompress_into(&mut state_ref.scratch_rgba)
            || state_ref.scratch_rgba.len() < expected
        {
            return None;
        }
        let image =
            egui::ColorImage::from_rgba_unmultiplied([w, h], &state_ref.scratch_rgba[..expected]);
        if state_ref.generation == generation {
            if let Some(tex) = &mut state_ref.texture {
                tex.set(image, egui::TextureOptions::LINEAR);
                state_ref.frame_idx = Some(fi);
                return Some(tex.clone());
            }
        }
        let handle = ctx.load_texture(
            format!("ov-{generation}-{asset_idx}"),
            image,
            egui::TextureOptions::LINEAR,
        );
        state_ref.generation = generation;
        state_ref.frame_idx = Some(fi);
        state_ref.texture = Some(handle.clone());
        Some(handle)
    }
}

#[derive(Debug, Clone, Default)]
pub struct OverlayTrackDraw {
    pub track_index: usize,
    pub visible: bool,
    pub interactive: bool,
    pub draggable: bool,
    pub click_through: bool,
    pub paused: bool,
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
    pub asset_index: Option<usize>,
    pub frame_index: usize,
    pub anim_speed: f32,
    pub anim_elapsed_ms: u64,
    pub anim_updated_at: Option<Instant>,
    pub chroma_key: Option<ChromaKeyParams>,
}

impl OverlayTrackDraw {
    /// Resolve `(frame_index, next_frame_in)` using `now` (`Instant::now()`).
    /// Returns `None` for `next_frame_in` if the track is static (`frames.len() <= 1`) or paused.
    pub fn resolve_frame(
        &self,
        asset: &OverlayAssetFrames,
        now: Instant,
    ) -> (usize, Option<Duration>) {
        if asset.frames.len() <= 1 {
            return (0, None);
        }
        let speed = if self.anim_speed.is_finite() && self.anim_speed > 0.0 {
            self.anim_speed
        } else {
            1.0
        };
        if self.paused {
            let (fi, _) = asset
                .timing
                .sample_elapsed(Duration::from_millis(self.anim_elapsed_ms), speed);
            return (fi, None);
        }
        if let Some(t0) = self.anim_updated_at {
            let elapsed = Duration::from_millis(self.anim_elapsed_ms)
                .saturating_add(now.saturating_duration_since(t0));
            return asset.timing.sample_elapsed(elapsed, speed);
        }
        (
            self.frame_index.min(asset.frames.len() - 1),
            asset.timing.sample(0, speed).1.map(Duration::from_millis),
        )
    }
}

#[derive(Debug, Clone, Default)]
pub struct OverlayRegionDraw {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub enabled: bool,
    pub passed: bool,
    pub name: String,
}

#[derive(Debug, Clone, Default)]
pub struct OverlayScene {
    pub enabled: bool,
    pub opacity: f32,
    pub show_regions: bool,
    pub interactive_mode: bool,
    pub layer: OverlayLayer,
    pub power_save: bool,
    pub tracks: Vec<OverlayTrackDraw>,
    pub regions: Vec<OverlayRegionDraw>,
}

impl OverlayScene {
    pub fn has_visible_content(&self) -> bool {
        self.enabled
            && (self
                .tracks
                .iter()
                .any(|t| t.visible && t.w >= 1.0 && t.h >= 1.0)
                || (self.show_regions && !self.regions.is_empty()))
    }

    pub fn next_frame_in(
        &self,
        assets: &[Option<OverlayAssetFrames>],
        now: Instant,
    ) -> Option<Duration> {
        if !self.enabled {
            return None;
        }
        let mut best: Option<Duration> = None;
        for track in &self.tracks {
            if !track.visible || track.paused || track.w < 1.0 || track.h < 1.0 {
                continue;
            }
            let Some(asset) = track
                .asset_index
                .and_then(|idx| assets.get(idx))
                .and_then(|a| a.as_ref())
            else {
                continue;
            };
            if asset.frames.len() <= 1 {
                continue;
            }
            let (_, next_in) = track.resolve_frame(asset, now);
            if let Some(d) = next_in {
                best = Some(best.map_or(d, |cur| cur.min(d)));
            }
        }
        best
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

#[derive(Debug, Clone)]
pub enum OverlayInputEvent {
    HoverEnter {
        track: usize,
        x: f32,
        y: f32,
    },
    HoverLeave {
        track: usize,
    },
    PointerDown {
        track: usize,
        button: MouseButton,
        x: f32,
        y: f32,
    },
    PointerUp {
        track: usize,
        button: MouseButton,
        x: f32,
        y: f32,
    },
    DragMove {
        track: usize,
        dx: f32,
        dy: f32,
    },
}

#[derive(Debug, Clone, Default)]
pub struct OverlayBackendStatus {
    pub backend_name: String,
    pub native_layer_shell: bool,
    pub surface_count: usize,
    pub active_outputs: Vec<String>,
    pub last_error: Option<String>,
}

enum BackendImpl {
    #[cfg(target_os = "linux")]
    WaylandLayer(wayland_layer::WaylandLayerBackend),
    ViewportFallback(ViewportFallbackBackend),
}

/// Unified overlay host owned by `AnimaApp`.
pub struct OverlayHost {
    backend: BackendImpl,
    input_rx: Receiver<OverlayInputEvent>,
    _input_tx: Sender<OverlayInputEvent>,
}

impl OverlayHost {
    pub fn new(egui_ctx: &egui::Context, target_format: wgpu::TextureFormat) -> Self {
        let (input_tx, input_rx) = mpsc::channel();

        #[cfg(target_os = "linux")]
        {
            match wayland_layer::WaylandLayerBackend::try_start(egui_ctx.clone(), input_tx.clone())
            {
                Ok(wl) => {
                    log::info!("overlay backend: Wayland wlr-layer-shell (wgpu)");
                    Self {
                        backend: BackendImpl::WaylandLayer(wl),
                        input_rx,
                        _input_tx: input_tx,
                    }
                }
                Err(err) => {
                    log::info!(
                        "Wayland layer-shell unavailable ({err:#}); using wgpu viewport fallback"
                    );
                    let reason = format!("{err}");
                    Self {
                        backend: BackendImpl::ViewportFallback(ViewportFallbackBackend::new(
                            target_format,
                            input_tx.clone(),
                            reason,
                        )),
                        input_rx,
                        _input_tx: input_tx,
                    }
                }
            }
        }

        #[cfg(not(target_os = "linux"))]
        {
            let _ = egui_ctx;
            Self {
                backend: BackendImpl::ViewportFallback(ViewportFallbackBackend::new(
                    target_format,
                    input_tx.clone(),
                    "native viewport".to_string(),
                )),
                input_rx,
                _input_tx: input_tx,
            }
        }
    }

    pub fn set_assets(&mut self, assets: Arc<Vec<Option<OverlayAssetFrames>>>) {
        match &mut self.backend {
            #[cfg(target_os = "linux")]
            BackendImpl::WaylandLayer(wl) => wl.send_assets(assets),
            BackendImpl::ViewportFallback(fb) => fb.set_assets(assets),
        }
    }

    pub fn update_scene(&mut self, scene: OverlayScene, next_frame_due: Option<Instant>) {
        match &mut self.backend {
            #[cfg(target_os = "linux")]
            BackendImpl::WaylandLayer(wl) => wl.update_scene(scene, next_frame_due),
            BackendImpl::ViewportFallback(fb) => fb.update_scene(scene, next_frame_due),
        }
    }

    pub fn render_viewports(
        &mut self,
        ctx: &egui::Context,
        monitors: &[MonitorInfo],
    ) -> Vec<(egui::ViewportId, Option<Duration>)> {
        match &mut self.backend {
            #[cfg(target_os = "linux")]
            BackendImpl::WaylandLayer(_) => {
                // Handled directly on the native wlr-layer-shell thread.
                Vec::new()
            }
            BackendImpl::ViewportFallback(fb) => fb.render_viewports(ctx, monitors),
        }
    }

    pub fn poll_events(&self) -> Vec<OverlayInputEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.input_rx.try_recv() {
            out.push(ev);
        }
        out
    }

    pub fn status(&self, monitors: &[MonitorInfo]) -> OverlayBackendStatus {
        match &self.backend {
            #[cfg(target_os = "linux")]
            BackendImpl::WaylandLayer(wl) => wl.status(),
            BackendImpl::ViewportFallback(fb) => fb.status(monitors),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mdaa::AssetFrame;

    fn dummy_raw_asset(delays: &[u32]) -> RawAsset {
        RawAsset {
            source: "test.gif".to_string(),
            frames: delays
                .iter()
                .map(|&d| AssetFrame::from_rgba(16, 16, &vec![255; 16 * 16 * 4], d))
                .collect(),
        }
    }

    #[test]
    fn zero_frame_delay_defaults_to_100ms_and_advances_frames() {
        let asset = OverlayAssetFrames::from_raw(&dummy_raw_asset(&[0, 0, 50]));
        assert_eq!(asset.frames[0].delay_ms, 100);
        assert_eq!(asset.frames[1].delay_ms, 100);
        assert_eq!(asset.frames[2].delay_ms, 50);

        let t0 = Instant::now();
        let track = OverlayTrackDraw {
            visible: true,
            w: 16.0,
            h: 16.0,
            asset_index: Some(0),
            anim_speed: 1.0,
            anim_elapsed_ms: 0,
            anim_updated_at: Some(t0),
            ..Default::default()
        };

        let (f0, next0) = track.resolve_frame(&asset, t0);
        assert_eq!(f0, 0);
        assert_eq!(next0, Some(Duration::from_millis(100)));

        let (f1, next1) = track.resolve_frame(&asset, t0 + Duration::from_millis(120));
        assert_eq!(f1, 1);
        assert_eq!(next1, Some(Duration::from_millis(80)));

        let (f2, next2) = track.resolve_frame(&asset, t0 + Duration::from_millis(210));
        assert_eq!(f2, 2);
        assert_eq!(next2, Some(Duration::from_millis(40)));
    }

    #[test]
    fn paused_or_static_overlay_schedules_no_timer() {
        let animated = OverlayAssetFrames::from_raw(&dummy_raw_asset(&[50, 50]));
        let static_asset = OverlayAssetFrames::from_raw(&dummy_raw_asset(&[100]));
        let t0 = Instant::now();

        let paused_track = OverlayTrackDraw {
            visible: true,
            paused: true,
            w: 16.0,
            h: 16.0,
            asset_index: Some(0),
            anim_speed: 1.0,
            anim_elapsed_ms: 60,
            anim_updated_at: None,
            ..Default::default()
        };
        let (fi, next_in) = paused_track.resolve_frame(&animated, t0 + Duration::from_secs(5));
        assert_eq!(fi, 1);
        assert_eq!(next_in, None);

        let static_track = OverlayTrackDraw {
            visible: true,
            paused: false,
            w: 16.0,
            h: 16.0,
            asset_index: Some(1),
            anim_speed: 1.0,
            anim_elapsed_ms: 0,
            anim_updated_at: Some(t0),
            ..Default::default()
        };
        let (sfi, s_next) = static_track.resolve_frame(&static_asset, t0 + Duration::from_secs(5));
        assert_eq!(sfi, 0);
        assert_eq!(s_next, None);

        let scene = OverlayScene {
            enabled: true,
            tracks: vec![paused_track, static_track],
            ..Default::default()
        };
        assert_eq!(
            scene.next_frame_in(&[Some(animated), Some(static_asset)], t0),
            None
        );
    }
}
