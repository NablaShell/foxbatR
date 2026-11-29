//! egui front-end: a control window plus one transparent click-through
//! viewport per monitor for the animation overlay.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result as AnyResult;
use eframe::egui;
use egui::{Align2, Color32, FontId, Pos2, Rect, RichText, Stroke, StrokeKind, Vec2};

use crate::audio::AudioEngine;
use crate::capture::{self, CaptureReceiver, CaptureSender, CaptureSpec, MonitorInfo};
use crate::i18n::{tr, Lang, TextKey};
use crate::matcher;
use crate::mdaa::{self, AssetFrame, MatchCfg, Meta, Pack, RefMode, ScoreMode};
use crate::platform::scheduler::{self, AnimTiming};
use crate::platform::{
    ChromaKeyParams, OverlayAssetFrames, OverlayHost, OverlayLayer, OverlayRegionDraw,
    OverlayScene, OverlayTrackDraw,
};
use crate::runtime::{self, LiveState, PackRuntime, RunOpts, SoundEvent};
use crate::scene::{OverlayInstance, SceneState, SpriteSheetParams};
use crate::settings::Settings;

const ACCENT: Color32 = Color32::from_rgb(120, 205, 255);
const GREEN: Color32 = Color32::from_rgb(92, 220, 140);
const AMBER: Color32 = Color32::from_rgb(255, 199, 90);
const RED: Color32 = Color32::from_rgb(255, 110, 110);
const DIM: Color32 = Color32::from_rgb(148, 155, 170);
const BG: Color32 = Color32::from_rgb(18, 20, 26);
const PANEL_BG: Color32 = Color32::from_rgb(24, 26, 33);
const SCREEN_BG: Color32 = Color32::from_rgb(13, 15, 20);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Preview,
    SceneObjects,
    Workshop,
    Details,
    AssetPrep,
    Log,
    Settings,
}

struct SceneObjectRuntime {
    rt: PackRuntime,
    overlay_assets: Vec<Option<OverlayAssetFrames>>,
    anim_accum_ms: u64,
    anim_resumed_at: Option<Instant>,
    load_error: Option<String>,
}

enum OverlayTrackOwner {
    SceneObject {
        instance_id: String,
        local_track: usize,
        matches_active_pack: bool,
    },
}

#[derive(Default)]
struct AnimTextureState {
    texture: Option<egui::TextureHandle>,
    current_frame: Option<usize>,
    scratch_rgba: Vec<u8>,
}

struct AnimAsset {
    frames: Vec<AssetFrame>,
    tex_state: std::sync::Mutex<AnimTextureState>,
    timing: AnimTiming,
}

struct LoadedPack {
    rt: PackRuntime,
    assets: Vec<Option<AnimAsset>>,
    overlay_assets: Arc<Vec<Option<OverlayAssetFrames>>>,
    asset_generation: u64,
}

struct SpriteSheetImportUi {
    open: bool,
    path: Option<PathBuf>,
    cols: u32,
    rows: u32,
    use_frame_count: bool,
    frame_count: usize,
    use_fps: bool,
    fps: f32,
    delay_ms: u32,
}

impl Default for SpriteSheetImportUi {
    fn default() -> Self {
        Self {
            open: false,
            path: None,
            cols: 4,
            rows: 4,
            use_frame_count: false,
            frame_count: 16,
            use_fps: true,
            fps: 12.0,
            delay_ms: 83,
        }
    }
}

pub struct AnimaApp {
    settings: Settings,
    start: Instant,

    monitors: Vec<MonitorInfo>,
    monitor_error: Option<String>,

    capture_tx: Option<CaptureSender>,
    capture_rx: Option<CaptureReceiver>,
    capture_error: Option<String>,
    capture_in_flight: bool,
    last_capture_req_ms: i64,
    last_scores: Vec<Option<f32>>,
    last_scores_ms: i64,
    last_tick_ms: i64,

    audio: AudioEngine,
    pack: Option<LoadedPack>,
    pack_path: Option<PathBuf>,
    /// Optional extra assets archive/folder (`None` = pack only).
    assets_path: Option<PathBuf>,
    state: LiveState,
    opts: RunOpts,
    tab: Tab,
    error: Option<String>,

    target_format: wgpu::TextureFormat,
    next_asset_gen: u64,
    overlay_host: OverlayHost,
    ai_prep: crate::ai_ui::AssetPrepState,
    workshop: crate::workshop::WorkshopState,

    scene_state: SceneState,
    lang: Lang,
    scene_runtimes: HashMap<String, SceneObjectRuntime>,
    scene_asset_map: HashMap<String, Vec<Option<usize>>>,
    overlay_track_owners: Vec<OverlayTrackOwner>,
    combined_assets_dirty: bool,
    drag_save_pending: bool,
    pack_anim_started_at: Option<Instant>,
    sprite_import: SpriteSheetImportUi,
}

impl AnimaApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        initial: Option<PathBuf>,
        initial_assets: Option<PathBuf>,
        autorun: bool,
    ) -> Self {
        let ctx = &cc.egui_ctx;
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = PANEL_BG;
        visuals.window_fill = PANEL_BG;
        visuals.extreme_bg_color = SCREEN_BG;
        visuals.override_text_color = Some(Color32::from_rgb(229, 232, 238));
        ctx.set_visuals(visuals);
        ctx.all_styles_mut(|style| {
            style.spacing.item_spacing = egui::vec2(8.0, 6.0);
            style.spacing.button_padding = egui::vec2(10.0, 5.0);
        });

        let target_format = cc
            .wgpu_render_state
            .as_ref()
            .map(|rs| rs.target_format)
            .unwrap_or(wgpu::TextureFormat::Bgra8Unorm);
        let overlay_host = OverlayHost::new(ctx, target_format);

        let settings = Settings::load();
        let mut scene_state = SceneState::load();
        let lang = scene_state.lang.unwrap_or_else(Lang::detect_from_env);
        scene_state.lang = Some(lang);
        let audio = AudioEngine::new();
        let mut app = Self {
            audio,
            settings,
            start: Instant::now(),
            monitors: Vec::new(),
            monitor_error: None,
            capture_tx: None,
            capture_rx: None,
            capture_error: None,
            capture_in_flight: false,
            last_capture_req_ms: -10_000,
            last_scores: Vec::new(),
            last_scores_ms: -10_000,
            last_tick_ms: -10_000,
            pack: None,
            pack_path: None,
            assets_path: None,
            state: empty_state(),
            opts: RunOpts::default(),
            tab: Tab::Preview,
            error: None,
            target_format,
            next_asset_gen: 1,
            overlay_host,
            ai_prep: crate::ai_ui::AssetPrepState::new(),
            workshop: crate::workshop::WorkshopState::new(),
            scene_state,
            lang,
            scene_runtimes: HashMap::new(),
            scene_asset_map: HashMap::new(),
            overlay_track_owners: Vec::new(),
            combined_assets_dirty: true,
            drag_save_pending: false,
            pack_anim_started_at: None,
            sprite_import: SpriteSheetImportUi::default(),
        };
        app.refresh_monitors();

        // The extra assets source is optional; ignore it when it vanished.
        // An explicit `--assets` argument wins over the remembered one.
        app.assets_path = initial_assets
            .or_else(|| app.settings.last_assets.as_ref().map(PathBuf::from))
            .filter(|p| p.exists());

        app.restore_scene_objects();

        let (auto, add_to_scene) = if let Some(cli_pack) = initial {
            (Some(cli_pack), true)
        } else {
            (
                app.settings
                    .last_pack
                    .as_ref()
                    .map(PathBuf::from)
                    .filter(|p| p.exists()),
                false,
            )
        };
        if let Some(path) = auto {
            app.load_pack_with_scene_flag(ctx, path, add_to_scene);
            if autorun && app.pack.is_some() {
                app.start_runtime(0);
            }
        }
        app.sync_combined_overlay_assets();
        app
    }

    fn now_ms(&self) -> i64 {
        self.start.elapsed().as_millis() as i64
    }

    fn sync_settings(&mut self) {
        self.opts.threshold = self.settings.threshold_override;
        self.opts.speed_mult = self.settings.speed_override;
        self.opts.anim_speed = self.settings.anim_speed_override;
        self.opts.interactive_overlay = self.settings.interactive_overlay;
        self.audio.enabled = self.settings.audio_enabled;
        self.audio.master = self.settings.master_volume;
    }

    fn refresh_monitors(&mut self) {
        match capture::list_monitors() {
            Ok(monitors) => {
                self.monitors = monitors;
                self.monitor_error = None;
            }
            Err(err) => {
                self.monitors.clear();
                self.monitor_error = Some(format!("{err:#}"));
            }
        }
        self.restart_capture();
    }

    fn restart_capture(&mut self) {
        // Dropping the old sender asks its worker to exit.
        self.capture_tx = None;
        self.capture_rx = None;
        self.capture_in_flight = false;

        let (tx, rx, err) = capture::start_worker();
        self.capture_tx = Some(tx);
        self.capture_rx = Some(rx);
        if let Some(err) = err {
            self.capture_error = Some(err);
        }
    }

    fn load_pack(&mut self, ctx: &egui::Context, path: PathBuf) {
        self.load_pack_with_scene_flag(ctx, path, true);
    }

    fn load_pack_with_scene_flag(
        &mut self,
        ctx: &egui::Context,
        path: PathBuf,
        add_to_scene_if_missing: bool,
    ) {
        self.stop_runtime(self.now_ms());
        let assets = self.assets_path.clone();
        match mdaa::load_pack(&path, assets.as_deref()) {
            Ok(raw) => {
                let (rt, raw_assets) = runtime::build_runtime(raw);
                let mut assets = Vec::with_capacity(raw_assets.len());
                let mut ov_assets = Vec::with_capacity(raw_assets.len());
                for (i, asset) in raw_assets.into_iter().enumerate() {
                    match asset {
                        Some(a) => {
                            ov_assets.push(Some(OverlayAssetFrames::from_raw(&a)));
                            assets.push(Some(make_asset(ctx, i, a)));
                        }
                        None => {
                            ov_assets.push(None);
                            assets.push(None);
                        }
                    }
                }
                let overlay_assets = Arc::new(ov_assets);
                let asset_generation = self.next_asset_gen;
                self.next_asset_gen += 1;
                self.last_scores = vec![None; rt.regions.len()];
                self.last_scores_ms = -10_000;
                self.state = LiveState::new(&rt);
                self.pack_path = Some(path.clone());
                self.pack = Some(LoadedPack {
                    rt,
                    assets,
                    overlay_assets,
                    asset_generation,
                });
                self.error = None;
                self.tab = Tab::Preview;
                self.settings.last_pack = Some(path.to_string_lossy().into_owned());
                self.settings.save();
                self.reload_matching_scene_objects(&path);
                let is_apng_overlay = anima_ai::is_animated_apng_file(&path);
                if add_to_scene_if_missing {
                    if let Some(existing_idx) =
                        self.scene_state.objects.iter().position(|o| o.pack_path == path)
                    {
                        if is_apng_overlay && !self.scene_state.objects[existing_idx].enabled {
                            self.set_scene_object_enabled(existing_idx, true);
                        }
                    } else if let Some(pack) = self.pack.as_ref() {
                        let position = self.initial_position_for_pack(&pack.rt);
                        let id = self.scene_state.next_id(&pack.rt.name);
                        let name = if pack.rt.name.is_empty() {
                            short_path(&path)
                        } else {
                            pack.rt.name.clone()
                        };
                        let z_order = self.scene_state.next_z_order();
                        let inst = OverlayInstance {
                            id: id.clone(),
                            name,
                            pack_path: path.clone(),
                            enabled: true,
                            paused: false,
                            position,
                            scale: 1.0,
                            speed: 1.0,
                            click_through: false,
                            z_order,
                            sprite_sheet: None,
                        };
                        let ov_clone: Vec<Option<OverlayAssetFrames>> =
                            pack.overlay_assets.iter().cloned().collect();
                        self.scene_runtimes.insert(
                            id,
                            SceneObjectRuntime {
                                rt: pack.rt.clone(),
                                overlay_assets: ov_clone,
                                anim_accum_ms: 0,
                                anim_resumed_at: Some(Instant::now()),
                                load_error: None,
                            },
                        );
                        self.scene_state.objects.push(inst);
                        if is_apng_overlay {
                            self.settings.overlay_enabled = true;
                            self.settings.save();
                        }
                        self.scene_state.save();
                    }
                }
                self.combined_assets_dirty = true;
                self.sync_combined_overlay_assets();
                if let Some(pack) = self.pack.as_ref() {
                    log::info!(
                        "loaded {} ({}) — {} regions, {} tracks",
                        pack.rt.name,
                        pack.rt.id,
                        pack.rt.regions.len(),
                        pack.rt.tracks.len()
                    );
                    for warning in &pack.rt.warnings {
                        log::warn!("pack warning: {warning}");
                    }
                }
            }
            Err(err) => {
                log::error!("cannot load {}: {err:#}", path.display());
                self.error = Some(format!("Cannot load {}: {err:#}", path.display()));
            }
        }
    }

    fn open_dialog(&mut self, ctx: &egui::Context) {
        let mut dialog = rfd::FileDialog::new()
            .add_filter(
                "Анимации и паки (*.mdaa, *.zip, *.gif, *.apng, *.png, *.webp, *.mof)",
                &["mdaa", "zip", "gif", "apng", "png", "webp", "mof"],
            )
            .add_filter(
                "Анимации (*.gif, *.apng, *.png, *.webp, *.mof)",
                &["gif", "apng", "png", "webp", "mof"],
            )
            .add_filter("All files", &["*"]);
        if let Some(dir) = self.dialog_start_dir() {
            dialog = dialog.set_directory(dir);
        }
        if let Some(path) = dialog.pick_file() {
            self.load_pack(ctx, path);
        }
    }

    fn open_folder_dialog(&mut self, ctx: &egui::Context) {
        let mut dialog = rfd::FileDialog::new();
        if let Some(dir) = self.dialog_start_dir() {
            dialog = dialog.set_directory(dir);
        }
        if let Some(path) = dialog.pick_folder() {
            self.load_pack(ctx, path);
        }
    }

    /// Let the user pick an extra assets archive or folder.  Reloads the open
    /// pack so missing assets are resolved immediately.
    fn choose_assets(&mut self, ctx: &egui::Context, folder: bool) {
        let mut dialog = rfd::FileDialog::new();
        if let Some(dir) = self.assets_path.clone().or_else(|| self.dialog_start_dir()) {
            let dir = if dir.is_dir() {
                dir
            } else {
                dir.parent()
                    .unwrap_or(std::path::Path::new("."))
                    .to_path_buf()
            };
            dialog = dialog.set_directory(dir);
        }
        if !folder {
            dialog = dialog
                .add_filter("Assets archive (*.zip, *.mdaa)", &["zip", "mdaa"])
                .add_filter("All files", &["*"]);
        }
        let picked = if folder {
            dialog.pick_folder()
        } else {
            dialog.pick_file()
        };
        if let Some(path) = picked {
            self.set_assets(ctx, Some(path));
        }
    }

    fn set_assets(&mut self, ctx: &egui::Context, path: Option<PathBuf>) {
        self.assets_path = path;
        self.settings.last_assets = self
            .assets_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());
        self.settings.save();
        if let Some(pack) = self.pack_path.clone() {
            self.load_pack(ctx, pack);
        }
    }

    fn dialog_start_dir(&self) -> Option<PathBuf> {
        self.pack_path.as_ref().and_then(|p| {
            if p.is_dir() {
                Some(p.clone())
            } else {
                p.parent().map(|d| d.to_path_buf())
            }
        })
    }

    fn start_runtime(&mut self, now: i64) {
        let Some(pack) = self.pack.as_ref() else {
            self.error = Some("Open a pack first.".to_string());
            return;
        };
        self.state.begin(&pack.rt, now);
        self.pack_anim_started_at = Some(Instant::now());
        log::info!(
            "runtime started: {} ({} regions, {:.0} ms cooldown)",
            pack.rt.name,
            pack.rt.regions.len(),
            pack.rt.cfg.cooldown_ms
        );
        self.last_tick_ms = now - 1_000;
        self.last_capture_req_ms = now - 1_000;
        self.last_scores = vec![None; pack.rt.regions.len()];
        self.last_scores_ms = now;
        self.capture_in_flight = false;
        if !pack.rt.has_usable_regions()
            && !pack.rt.has_interactive_tracks()
            && !self.settings.interactive_overlay
        {
            self.error = Some(
                "This pack has no reference frames; use “Test 3s” to preview the animation."
                    .to_string(),
            );
        } else {
            self.error = None;
        }
    }

    fn stop_runtime(&mut self, now: i64) {
        if let Some(pack) = self.pack.as_ref() {
            if self.state.running {
                log::info!("runtime stopped");
            }
            self.state.stop(&pack.rt, now);
        }
        self.pack_anim_started_at = None;
        self.capture_in_flight = false;
    }

    fn simulate(&mut self, now: i64) {
        if !self.state.running {
            self.start_runtime(now);
        }
        self.state.simulate_until_ms = now + 3_000;
    }

    fn effective_mode(&self, rt: &PackRuntime) -> ScoreMode {
        match self.settings.matcher.as_str() {
            "ahash" => ScoreMode::AHash,
            "enhanced" => ScoreMode::Enhanced,
            "sift" => ScoreMode::SiftLib,
            _ => rt.cfg.mode,
        }
    }

    fn threshold(&self) -> f32 {
        self.pack
            .as_ref()
            .map(|p| self.opts.threshold(&p.rt))
            .unwrap_or(0.75)
    }

    // ------------------------------------------------------------------
    // Runtime pumping
    // ------------------------------------------------------------------

    fn pump_capture(&mut self, now: i64) {
        if !self.state.running {
            return;
        }
        let interval = capture_interval_ms(&self.settings);

        if now - self.last_capture_req_ms > 2_000 {
            self.capture_in_flight = false;
        }

        let Some(pack) = self.pack.as_ref() else {
            return;
        };
        if pack.rt.regions.is_empty() {
            return;
        }

        if !self.capture_in_flight && now - self.last_capture_req_ms >= interval {
            let specs: Vec<CaptureSpec> = pack
                .rt
                .regions
                .iter()
                .map(|r| CaptureSpec {
                    x: r.x,
                    y: r.y,
                    w: r.w,
                    h: r.h,
                })
                .collect();
            if let Some(tx) = self.capture_tx.as_ref() {
                let _ = tx.try_send(specs);
                self.last_capture_req_ms = now;
                self.capture_in_flight = true;
            }
        }

        let mut reply = None;
        if let Some(rx) = self.capture_rx.as_ref() {
            while let Ok(frames) = rx.try_recv() {
                reply = Some(frames);
            }
        }
        if let Some(frames) = reply {
            self.capture_in_flight = false;
            let (step, _) = if pack.rt.cfg.ref_mode == RefMode::Sequencer {
                self.state.compare_step(&pack.rt, now)
            } else {
                (0, false)
            };
            let mode = self.effective_mode(&pack.rt);
            let scores = compute_scores(&pack.rt, &self.state, mode, step, &frames);
            let first_err = frames.iter().find_map(|r| r.as_ref().err());
            self.capture_error = first_err.map(|e| format!("{e:#}"));
            self.last_scores = scores;
            self.last_scores_ms = now;
        }
    }

    fn pump_runtime(&mut self, now: i64) {
        if !self.state.running {
            return;
        }
        let interval = capture_interval_ms(&self.settings);
        if now - self.last_tick_ms < interval {
            return;
        }
        self.last_tick_ms = now;

        let Some(pack) = self.pack.as_ref() else {
            return;
        };
        let n = pack.rt.regions.len();
        let simulated = now < self.state.simulate_until_ms;
        let scores: Vec<Option<f32>> = if simulated {
            vec![None; n]
        } else if now - self.last_scores_ms <= interval * 4 {
            let mut current = self.last_scores.clone();
            current.resize(n, None);
            current
        } else {
            vec![None; n]
        };

        let mut sounds: Vec<SoundEvent> = Vec::new();
        self.state
            .tick(now, &pack.rt, &self.opts, &scores, simulated, &mut sounds);
        for sound in &sounds {
            self.audio.play(sound);
        }
    }

    fn pump_overlay_input(&mut self, now: i64) {
        let events = self.overlay_host.poll_events();
        if events.is_empty() {
            return;
        }
        let mut sounds: Vec<SoundEvent> = Vec::new();
        for ev in &events {
            let track_idx = match *ev {
                crate::platform::OverlayInputEvent::HoverEnter { track, .. }
                | crate::platform::OverlayInputEvent::HoverLeave { track }
                | crate::platform::OverlayInputEvent::PointerDown { track, .. }
                | crate::platform::OverlayInputEvent::PointerUp { track, .. }
                | crate::platform::OverlayInputEvent::DragMove { track, .. } => track,
            };
            let Some(owner) = self.overlay_track_owners.get(track_idx) else {
                continue;
            };
            let OverlayTrackOwner::SceneObject {
                instance_id,
                local_track,
                matches_active_pack,
            } = owner;
            let instance_id = instance_id.clone();
            let local_track = *local_track;
            let matches_active_pack = *matches_active_pack;

            match *ev {
                crate::platform::OverlayInputEvent::DragMove { dx, dy, .. } => {
                    if let Some(inst) = self
                        .scene_state
                        .objects
                        .iter_mut()
                        .find(|o| o.id == instance_id)
                    {
                        inst.position[0] += dx;
                        inst.position[1] += dy;
                        self.drag_save_pending = true;
                    }
                }
                crate::platform::OverlayInputEvent::PointerUp { .. } if self.drag_save_pending => {
                    self.drag_save_pending = false;
                    self.scene_state.save();
                }
                _ => {}
            }

            if matches_active_pack {
                if let Some(pack) = self.pack.as_ref() {
                    let mapped = match *ev {
                        crate::platform::OverlayInputEvent::HoverEnter { x, y, .. } => {
                            crate::platform::OverlayInputEvent::HoverEnter {
                                track: local_track,
                                x,
                                y,
                            }
                        }
                        crate::platform::OverlayInputEvent::HoverLeave { .. } => {
                            crate::platform::OverlayInputEvent::HoverLeave { track: local_track }
                        }
                        crate::platform::OverlayInputEvent::PointerDown { button, x, y, .. } => {
                            crate::platform::OverlayInputEvent::PointerDown {
                                track: local_track,
                                button,
                                x,
                                y,
                            }
                        }
                        crate::platform::OverlayInputEvent::PointerUp { button, x, y, .. } => {
                            crate::platform::OverlayInputEvent::PointerUp {
                                track: local_track,
                                button,
                                x,
                                y,
                            }
                        }
                        crate::platform::OverlayInputEvent::DragMove { dx, dy, .. } => {
                            crate::platform::OverlayInputEvent::DragMove {
                                track: local_track,
                                dx,
                                dy,
                            }
                        }
                    };
                    self.state.handle_overlay_input(
                        now,
                        &pack.rt,
                        &mapped,
                        self.settings.interactive_overlay,
                        &mut sounds,
                    );
                }
            }
        }
        for sound in &sounds {
            self.audio.play(sound);
        }
    }

    // ------------------------------------------------------------------
    // Scene / Overlay Manager
    // ------------------------------------------------------------------

    fn primary_screen_center(&self) -> [f32; 2] {
        self.monitors
            .first()
            .map(|m| {
                let (x, y, w, h) = m.logical_rect();
                [x + w * 0.5, y + h * 0.5]
            })
            .unwrap_or([960.0, 540.0])
    }

    fn initial_position_for_pack(&self, rt: &PackRuntime) -> [f32; 2] {
        if let Some(tr) = rt.tracks.first() {
            let (cx, cy) = runtime::track_default_center(tr);
            let inside = self.monitors.iter().any(|m| {
                let (mx, my, mw, mh) = m.logical_rect();
                cx >= mx && cx <= mx + mw && cy >= my && cy <= my + mh
            });
            if inside || self.monitors.is_empty() {
                return [cx, cy];
            }
        }
        self.primary_screen_center()
    }

    fn restore_scene_objects(&mut self) {
        let mut any_enabled = false;
        for i in 0..self.scene_state.objects.len() {
            if self.scene_state.objects[i].enabled {
                any_enabled = true;
                self.ensure_scene_object_loaded(i);
            }
        }
        if any_enabled {
            self.settings.overlay_enabled = true;
        }
        self.combined_assets_dirty = true;
    }

    fn reload_matching_scene_objects(&mut self, path: &std::path::Path) {
        for i in 0..self.scene_state.objects.len() {
            if self.scene_state.objects[i].pack_path == path && self.scene_state.objects[i].enabled
            {
                let id = self.scene_state.objects[i].id.clone();
                self.scene_runtimes.remove(&id);
                self.ensure_scene_object_loaded(i);
            }
        }
        self.combined_assets_dirty = true;
    }

    fn ensure_scene_object_loaded(&mut self, idx: usize) {
        let Some(inst) = self.scene_state.objects.get(idx).cloned() else {
            return;
        };
        if self.scene_runtimes.contains_key(&inst.id) {
            return;
        }
        let extra_assets = self.assets_path.as_deref();
        let load_res = if let Some(params) = inst.sprite_sheet.as_ref() {
            mdaa::load_sprite_sheet_pack(
                &inst.pack_path,
                params.cols,
                params.rows,
                params.frame_count,
                params.frame_delay_ms,
            )
        } else {
            mdaa::load_pack(&inst.pack_path, extra_assets)
        };
        match load_res {
            Ok(raw) => {
                let (rt, raw_assets) = runtime::build_runtime(raw);
                let overlay_assets: Vec<Option<OverlayAssetFrames>> = raw_assets
                    .into_iter()
                    .map(|opt| opt.map(|a| OverlayAssetFrames::from_raw(&a)))
                    .collect();
                self.scene_runtimes.insert(
                    inst.id,
                    SceneObjectRuntime {
                        rt,
                        overlay_assets,
                        anim_accum_ms: 0,
                        anim_resumed_at: if inst.paused {
                            None
                        } else {
                            Some(Instant::now())
                        },
                        load_error: None,
                    },
                );
            }
            Err(err) => {
                let msg = format!("{err:#}");
                log::warn!(
                    "scene object '{}' ({}) failed to load: {msg}",
                    inst.name,
                    inst.pack_path.display()
                );
                self.scene_runtimes.insert(
                    inst.id,
                    SceneObjectRuntime {
                        rt: empty_state_pack(),
                        overlay_assets: Vec::new(),
                        anim_accum_ms: 0,
                        anim_resumed_at: None,
                        load_error: Some(msg),
                    },
                );
            }
        }
        self.combined_assets_dirty = true;
    }

    fn add_scene_object(&mut self, path: PathBuf) {
        self.add_scene_object_internal(path, None);
    }

    fn add_sprite_sheet_object(&mut self, path: PathBuf, params: SpriteSheetParams) {
        self.add_scene_object_internal(path, Some(params));
    }

    fn add_scene_object_internal(
        &mut self,
        path: PathBuf,
        sprite_sheet: Option<SpriteSheetParams>,
    ) {
        let extra_assets = self.assets_path.as_deref();
        let load_res = if let Some(params) = sprite_sheet.as_ref() {
            mdaa::load_sprite_sheet_pack(
                &path,
                params.cols,
                params.rows,
                params.frame_count,
                params.frame_delay_ms,
            )
        } else {
            mdaa::load_pack(&path, extra_assets)
        };
        match load_res {
            Ok(raw) => {
                let (rt, raw_assets) = runtime::build_runtime(raw);
                let overlay_assets: Vec<Option<OverlayAssetFrames>> = raw_assets
                    .into_iter()
                    .map(|opt| opt.map(|a| OverlayAssetFrames::from_raw(&a)))
                    .collect();
                let name = if rt.name.is_empty() {
                    short_path(&path)
                } else {
                    rt.name.clone()
                };
                let id = self.scene_state.next_id(&name);
                let position = self.initial_position_for_pack(&rt);
                let z_order = self.scene_state.next_z_order();
                let inst = OverlayInstance {
                    id: id.clone(),
                    name,
                    pack_path: path,
                    enabled: true,
                    paused: false,
                    position,
                    scale: 1.0,
                    speed: 1.0,
                    click_through: false,
                    z_order,
                    sprite_sheet,
                };
                self.scene_runtimes.insert(
                    id,
                    SceneObjectRuntime {
                        rt,
                        overlay_assets,
                        anim_accum_ms: 0,
                        anim_resumed_at: Some(Instant::now()),
                        load_error: None,
                    },
                );
                self.scene_state.objects.push(inst);
                self.settings.overlay_enabled = true;
                self.settings.save();
                self.scene_state.save();
                self.combined_assets_dirty = true;
                self.sync_combined_overlay_assets();
                self.error = None;
            }
            Err(err) => {
                self.error = Some(format!(
                    "Не удалось добавить объект {}: {err:#}",
                    path.display()
                ));
            }
        }
    }

    fn set_scene_object_enabled(&mut self, idx: usize, enabled: bool) {
        let Some(inst) = self.scene_state.objects.get_mut(idx) else {
            return;
        };
        if inst.enabled == enabled {
            return;
        }
        inst.enabled = enabled;
        let id = inst.id.clone();
        if enabled {
            if !self.settings.overlay_enabled {
                self.settings.overlay_enabled = true;
                self.settings.save();
            }
            self.ensure_scene_object_loaded(idx);
        } else {
            // Free decoded assets/textures when hidden while preserving position & settings.
            self.scene_runtimes.remove(&id);
        }
        self.scene_state.save();
        self.combined_assets_dirty = true;
        self.sync_combined_overlay_assets();
    }

    fn toggle_scene_object_paused(&mut self, idx: usize) {
        let Some(inst) = self.scene_state.objects.get_mut(idx) else {
            return;
        };
        let now = Instant::now();
        inst.paused = !inst.paused;
        let paused = inst.paused;
        let id = inst.id.clone();
        if let Some(rt_obj) = self.scene_runtimes.get_mut(&id) {
            if paused {
                if let Some(t0) = rt_obj.anim_resumed_at.take() {
                    rt_obj.anim_accum_ms = rt_obj
                        .anim_accum_ms
                        .saturating_add(now.saturating_duration_since(t0).as_millis() as u64);
                }
            } else {
                rt_obj.anim_resumed_at = Some(now);
            }
        }
        self.scene_state.save();
    }

    fn center_scene_object(&mut self, idx: usize) {
        let center = self.primary_screen_center();
        if let Some(inst) = self.scene_state.objects.get_mut(idx) {
            inst.position = center;
            if self.pack_path.as_ref() == Some(&inst.pack_path) {
                for tr in &mut self.state.tracks {
                    tr.drag_dx = 0.0;
                    tr.drag_dy = 0.0;
                }
            }
        }
        self.scene_state.save();
    }

    fn remove_scene_object(&mut self, idx: usize) {
        if idx >= self.scene_state.objects.len() {
            return;
        }
        let removed = self.scene_state.objects.remove(idx);
        self.scene_runtimes.remove(&removed.id);
        self.scene_state.save();
        self.combined_assets_dirty = true;
        self.sync_combined_overlay_assets();
    }

    fn sorted_enabled_scene_indices(&self) -> Vec<usize> {
        let mut indices: Vec<usize> = self
            .scene_state
            .objects
            .iter()
            .enumerate()
            .filter(|(_, o)| o.enabled)
            .map(|(i, _)| i)
            .collect();
        indices.sort_by_key(|&i| (self.scene_state.objects[i].z_order, i));
        indices
    }

    fn sync_combined_overlay_assets(&mut self) {
        if !self.combined_assets_dirty {
            return;
        }
        self.combined_assets_dirty = false;
        self.scene_asset_map.clear();
        let mut combined: Vec<Option<OverlayAssetFrames>> = Vec::new();
        for idx in self.sorted_enabled_scene_indices() {
            let inst = &self.scene_state.objects[idx];
            if let Some(rt_obj) = self.scene_runtimes.get(&inst.id) {
                let mut mapping = Vec::with_capacity(rt_obj.overlay_assets.len());
                for ov_opt in &rt_obj.overlay_assets {
                    if let Some(ov) = ov_opt {
                        let global_idx = combined.len();
                        combined.push(Some(ov.clone()));
                        mapping.push(Some(global_idx));
                    } else {
                        mapping.push(None);
                    }
                }
                self.scene_asset_map.insert(inst.id.clone(), mapping);
            }
        }
        self.overlay_host.set_assets(Arc::new(combined));
    }

    // ------------------------------------------------------------------
    // Overlay
    // ------------------------------------------------------------------

    fn build_overlay_scene(&mut self) -> (OverlayScene, Option<Duration>) {
        self.sync_combined_overlay_assets();
        let layer = OverlayLayer::from_setting(&self.settings.overlay_layer);
        let now = Instant::now();
        let mut tracks = Vec::new();
        let mut owners = Vec::new();
        let mut min_next_delay: Option<Duration> = None;

        let sorted_indices = self.sorted_enabled_scene_indices();
        for idx in sorted_indices {
            let inst = &self.scene_state.objects[idx];
            let Some(rt_obj) = self.scene_runtimes.get(&inst.id) else {
                continue;
            };
            if rt_obj.load_error.is_some() {
                continue;
            }
            let matches_active_pack = self.pack_path.as_ref() == Some(&inst.pack_path);
            let active_live = matches_active_pack
                && self.state.running
                && rt_obj.rt.has_usable_regions();
            let base_anim_speed = self
                .settings
                .anim_speed_override
                .unwrap_or(rt_obj.rt.anim_speed);
            let inst_speed = if inst.speed.is_finite() {
                inst.speed.clamp(0.1, 5.0)
            } else {
                1.0
            };
            let anim_speed = base_anim_speed * inst_speed;
            let inst_scale = (self.settings.overlay_scale * inst.scale).clamp(0.05, 10.0);

            let base0 = rt_obj
                .rt
                .tracks
                .first()
                .map(runtime::track_default_center)
                .unwrap_or((inst.position[0], inst.position[1]));

            let obj_elapsed = if inst.paused {
                Duration::from_millis(rt_obj.anim_accum_ms)
            } else if let Some(t0) = rt_obj.anim_resumed_at {
                Duration::from_millis(rt_obj.anim_accum_ms)
                    .saturating_add(now.saturating_duration_since(t0))
            } else {
                Duration::from_millis(rt_obj.anim_accum_ms)
            };

            for (li, track) in rt_obj.rt.tracks.iter().enumerate() {
                let (visible, base_cx, base_cy, t_local) = if active_live {
                    let live = self.state.tracks.get(li).copied().unwrap_or_default();
                    (
                        self.state.active && live.visible,
                        live.cx - live.drag_dx,
                        live.cy - live.drag_dy,
                        live.t_local,
                    )
                } else {
                    let t_ms = obj_elapsed.as_millis().min(i64::MAX as u128) as i64;
                    let loop_len = runtime::track_loop_length_ms(track);
                    let t_loc = if loop_len > 0 {
                        t_ms.rem_euclid(loop_len)
                    } else {
                        t_ms
                    };
                    let (bx, by) = runtime::track_center(track, t_loc);
                    let vis = if track.actions.is_empty() {
                        true
                    } else {
                        runtime::track_visibility(track, t_loc)
                    };
                    (vis, bx, by, t_loc)
                };
                let _ = t_local;

                let cx = inst.position[0] + (base_cx - base0.0);
                let cy = inst.position[1] + (base_cy - base0.1);

                let local_asset = rt_obj.overlay_assets.get(li).and_then(|a| a.as_ref());
                let global_asset_idx = self
                    .scene_asset_map
                    .get(&inst.id)
                    .and_then(|m| m.get(li))
                    .copied()
                    .flatten();

                let (w, h, frame_index, next_in) = match local_asset {
                    Some(a) if !a.frames.is_empty() => {
                        let (fi, next_d) = a.timing.sample_elapsed(obj_elapsed, anim_speed);
                        let next_d = if a.frames.len() <= 1 || inst.paused {
                            None
                        } else {
                            next_d
                        };
                        (
                            a.frames[0].w as f32 * inst_scale,
                            a.frames[0].h as f32 * inst_scale,
                            fi,
                            next_d,
                        )
                    }
                    _ => (0.0, 0.0, 0, None),
                };

                if self.settings.overlay_enabled && visible {
                    if let Some(d) = next_in {
                        min_next_delay = Some(min_next_delay.map_or(d, |cur| cur.min(d)));
                    }
                }

                let combined_track_index = tracks.len();
                tracks.push(OverlayTrackDraw {
                    track_index: combined_track_index,
                    visible,
                    interactive: track.interactive,
                    draggable: track.draggable,
                    click_through: inst.click_through,
                    paused: inst.paused,
                    cx,
                    cy,
                    w,
                    h,
                    asset_index: global_asset_idx,
                    frame_index,
                    anim_speed,
                    anim_elapsed_ms: rt_obj.anim_accum_ms,
                    anim_updated_at: if inst.paused {
                        None
                    } else {
                        rt_obj.anim_resumed_at
                    },
                    chroma_key: track.chroma_key.as_ref().map(ChromaKeyParams::from),
                });
                owners.push(OverlayTrackOwner::SceneObject {
                    instance_id: inst.id.clone(),
                    local_track: li,
                    matches_active_pack,
                });
            }
        }
        self.overlay_track_owners = owners;

        let threshold = self.threshold();
        let regions = self
            .pack
            .as_ref()
            .map(|pack| {
                pack.rt
                    .regions
                    .iter()
                    .enumerate()
                    .map(|(i, r)| {
                        let score = self.state.scores.get(i).copied().flatten();
                        OverlayRegionDraw {
                            x: r.x as f32,
                            y: r.y as f32,
                            w: r.w as f32,
                            h: r.h as f32,
                            enabled: self.state.enabled.get(i).copied().unwrap_or(true),
                            passed: score.map(|s| s >= threshold).unwrap_or(false),
                            name: if r.name.is_empty() {
                                r.id.clone()
                            } else {
                                r.name.clone()
                            },
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        let scene = OverlayScene {
            enabled: self.settings.overlay_enabled,
            opacity: self.settings.overlay_opacity.clamp(0.0, 1.0),
            show_regions: self.settings.show_region_boxes,
            interactive_mode: self.settings.interactive_overlay,
            layer,
            power_save: self.settings.power_save_when_occluded,
            tracks,
            regions,
        };
        (scene, min_next_delay)
    }

    // ------------------------------------------------------------------
    // UI
    // ------------------------------------------------------------------

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        egui::Panel::top("topbar")
            .frame(
                egui::Frame::NONE
                    .fill(PANEL_BG)
                    .inner_margin(egui::Margin::symmetric(12, 8)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Anima Runner")
                            .size(17.0)
                            .strong()
                            .color(ACCENT),
                    );
                    ui.separator();

                    if ui.button(tr(lang, TextKey::OpenPack)).clicked() {
                        let ctx = ui.ctx().clone();
                        self.open_dialog(&ctx);
                    }
                    if ui
                        .button(tr(lang, TextKey::Folder))
                        .on_hover_text(tr(lang, TextKey::FolderHover))
                        .clicked()
                    {
                        let ctx = ui.ctx().clone();
                        self.open_folder_dialog(&ctx);
                    }
                    let can_reload = self.pack_path.is_some();
                    if ui
                        .add_enabled(can_reload, egui::Button::new(tr(lang, TextKey::Reload)))
                        .clicked()
                    {
                        if let Some(path) = self.pack_path.clone() {
                            let ctx = ui.ctx().clone();
                            self.load_pack(&ctx, path);
                        }
                    }

                    let assets_label = match &self.assets_path {
                        Some(path) => format!(
                            "{}: {}",
                            lang.pick("Assets", "Ассеты"),
                            short_path(path)
                        ),
                        None => tr(lang, TextKey::Assets).to_string(),
                    };
                    let mut pick_assets_file = false;
                    let mut pick_assets_dir = false;
                    let mut clear_assets = false;
                    ui.menu_button(assets_label, |ui| {
                        if ui.button(tr(lang, TextKey::ArchiveOrFile)).clicked() {
                            pick_assets_file = true;
                            ui.close();
                        }
                        if ui.button(tr(lang, TextKey::Folder)).clicked() {
                            pick_assets_dir = true;
                            ui.close();
                        }
                        if self.assets_path.is_some() {
                            ui.separator();
                            if ui.button(tr(lang, TextKey::Clear)).clicked() {
                                clear_assets = true;
                                ui.close();
                            }
                        }
                    })
                    .response
                    .on_hover_text(tr(lang, TextKey::AssetsHover));
                    if pick_assets_file {
                        let ctx = ui.ctx().clone();
                        self.choose_assets(&ctx, false);
                    }
                    if pick_assets_dir {
                        let ctx = ui.ctx().clone();
                        self.choose_assets(&ctx, true);
                    }
                    if clear_assets {
                        let ctx = ui.ctx().clone();
                        self.set_assets(&ctx, None);
                    }

                    ui.separator();

                    let now = self.now_ms();
                    let running = self.state.running;
                    let run_label = if running {
                        tr(lang, TextKey::Stop)
                    } else {
                        tr(lang, TextKey::Run)
                    };
                    let run_color = if running { RED } else { GREEN };
                    if ui
                        .add(
                            egui::Button::new(RichText::new(run_label).strong())
                                .fill(run_color.gamma_multiply(0.25)),
                        )
                        .clicked()
                    {
                        if running {
                            self.stop_runtime(now);
                        } else {
                            self.start_runtime(now);
                        }
                    }
                    if ui
                        .add_enabled(
                            self.pack.is_some(),
                            egui::Button::new(tr(lang, TextKey::Test3s))
                                .fill(AMBER.gamma_multiply(0.2)),
                        )
                        .clicked()
                    {
                        self.simulate(now);
                    }

                    ui.separator();
                    ui.checkbox(&mut self.settings.overlay_enabled, tr(lang, TextKey::Overlay));
                    ui.checkbox(&mut self.settings.audio_enabled, tr(lang, TextKey::Audio));

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let lang_btn_label = format!("🌐 {}", lang.code());
                        if ui
                            .add(egui::Button::new(RichText::new(lang_btn_label).small().strong()))
                            .on_hover_text(tr(lang, TextKey::LangToggleTooltip))
                            .clicked()
                        {
                            self.lang = self.lang.toggle();
                            self.scene_state.lang = Some(self.lang);
                            self.scene_state.save();
                        }
                        let (text, color) = status_label(&self.state, lang);
                        status_badge(ui, text, color);
                        if let Some(pack) = self.pack.as_ref() {
                            let best_pct = self.state.best * 100.0;
                            let th_pct = self.opts.threshold(&pack.rt) * 100.0;
                            let summary = match lang {
                                Lang::En => format!("best {best_pct:.0}% · th {th_pct:.0}%"),
                                Lang::Ru => format!("лучш. {best_pct:.0}% · порог {th_pct:.0}%"),
                            };
                            ui.label(RichText::new(summary).color(DIM));
                        }
                    });
                });
            });
    }

    fn bottom_panel(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        egui::Panel::bottom("activity")
            .frame(
                egui::Frame::NONE
                    .fill(PANEL_BG)
                    .inner_margin(egui::Margin::symmetric(12, 6)),
            )
            .exact_size(118.0)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(tr(lang, TextKey::Activity)).strong());
                    ui.label(RichText::new(tr(lang, TextKey::NewestFirst)).small().color(DIM));
                });
                egui::ScrollArea::vertical()
                    .stick_to_bottom(true)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if self.state.events.is_empty() {
                            ui.label(RichText::new(tr(lang, TextKey::NoEventsYet)).color(DIM));
                        }
                        for event in self.state.events.iter().rev() {
                            ui.label(RichText::new(event).monospace().size(11.5).color(DIM));
                        }
                    });
            });
    }

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("sidebar")
            .resizable(true)
            .default_size(300.0)
            .size_range(250.0..=430.0)
            .frame(
                egui::Frame::NONE
                    .fill(BG)
                    .inner_margin(egui::Margin::symmetric(10, 8)),
            )
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        self.sidebar_contents(ui);
                    });
            });
    }

    fn sidebar_contents(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        let Some(pack) = self.pack.as_ref() else {
            ui.add_space(8.0);
            ui.label(RichText::new(tr(lang, TextKey::NoPackLoaded)).strong());
            ui.label(
                RichText::new(tr(lang, TextKey::DropPackHint))
                    .color(DIM)
                    .small(),
            );
            return;
        };

        let threshold = self.opts.threshold(&pack.rt);
        let best = self.state.best;

        ui.add_space(2.0);
        ui.label(RichText::new(&pack.rt.name).size(16.0).strong());
        ui.label(RichText::new(&pack.rt.id).small().color(DIM));
        if let Some(path) = &self.assets_path {
            ui.label(
                RichText::new(format!(
                    "{}: {}",
                    lang.pick("assets", "ассеты"),
                    short_path(path)
                ))
                .small()
                .color(ACCENT),
            )
            .on_hover_text(path.display().to_string());
        }

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let (text, color) = status_label(&self.state, lang);
            status_badge(ui, text, color);
            let trig_txt = match lang {
                Lang::En => format!("{} triggers", self.state.fired_count),
                Lang::Ru => format!("срабатываний: {}", self.state.fired_count),
            };
            ui.label(RichText::new(trig_txt).color(DIM).small());
        });
        ui.add(
            egui::ProgressBar::new(if self.state.running {
                best.clamp(0.0, 1.0)
            } else {
                0.0
            })
            .fill(score_color(best, threshold))
            .text(
                RichText::new(match lang {
                    Lang::En => format!("{:.0}%  (threshold {:.0}%)", best * 100.0, threshold * 100.0),
                    Lang::Ru => format!("{:.0}%  (порог {:.0}%)", best * 100.0, threshold * 100.0),
                })
                .size(11.0),
            )
            .desired_height(16.0),
        );
        ui.label(
            RichText::new(match lang {
                Lang::En => format!(
                    "matcher {:?} · {} fps · {} tracks",
                    pack.rt.cfg.mode,
                    pack.rt.fps,
                    pack.rt.tracks.len()
                ),
                Lang::Ru => format!(
                    "матчер {:?} · {} fps · {} треков",
                    pack.rt.cfg.mode,
                    pack.rt.fps,
                    pack.rt.tracks.len()
                ),
            })
            .small()
            .color(DIM),
        );

        if let Some(err) = &self.error {
            ui.add_space(4.0);
            ui.colored_label(RED, err);
        }
        if let Some(err) = &self.capture_error {
            ui.add_space(4.0);
            ui.colored_label(
                AMBER,
                format!("{}: {err}", lang.pick("capture", "захват")),
            );
        }
        if let Some(err) = &self.monitor_error {
            ui.add_space(4.0);
            ui.colored_label(
                AMBER,
                format!("{}: {err}", lang.pick("displays", "дисплеи")),
            );
        }

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(4.0);

        // --- regions ------------------------------------------------------
        ui.label(RichText::new(tr(lang, TextKey::Regions)).strong());
        struct RegionRow {
            enabled: bool,
            name: String,
            geometry: String,
            frames: usize,
            seq: usize,
            score: Option<f32>,
        }
        let rows: Vec<RegionRow> = pack
            .rt
            .regions
            .iter()
            .enumerate()
            .map(|(i, r)| RegionRow {
                enabled: self.state.enabled.get(i).copied().unwrap_or(true),
                name: if r.name.is_empty() {
                    r.id.clone()
                } else {
                    r.name.clone()
                },
                geometry: format!("{:.0}x{:.0} @ {},{}", r.w, r.h, r.x, r.y),
                frames: r.clip_frames,
                seq: r.seq.len(),
                score: self.state.scores.get(i).copied().flatten(),
            })
            .collect();

        for (i, row) in rows.iter().enumerate() {
            ui.horizontal(|ui| {
                let mut enabled = row.enabled;
                if ui.checkbox(&mut enabled, "").changed() {
                    if let Some(slot) = self.state.enabled.get_mut(i) {
                        *slot = enabled;
                    }
                }
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&row.name).strong().size(12.0));
                        if row.seq > 0 {
                            ui.label(
                                RichText::new(format!("seq[{}]", row.seq))
                                    .small()
                                    .color(ACCENT),
                            );
                        }
                        ui.label(RichText::new(&row.geometry).small().color(DIM));
                    });
                    let score = row.score.unwrap_or(0.0);
                    let fill = if row.score.is_some() {
                        score_color(score, threshold)
                    } else {
                        Color32::from_rgb(60, 64, 74)
                    };
                    ui.add(
                        egui::ProgressBar::new(score.clamp(0.0, 1.0))
                            .fill(fill)
                            .text(
                                RichText::new(match row.score {
                                    Some(s) => format!(
                                        "{:.0}%  {} {}",
                                        s * 100.0,
                                        row.frames,
                                        lang.pick("frames", "кадр.")
                                    ),
                                    None => format!(
                                        "{} · {} {}",
                                        lang.pick("no score", "нет оценки"),
                                        row.frames,
                                        lang.pick("frames", "кадр.")
                                    ),
                                })
                                .size(10.0),
                            )
                            .desired_height(13.0),
                    );
                });
            });
        }

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(4.0);

        // --- tracks -------------------------------------------------------
        ui.label(RichText::new(tr(lang, TextKey::Tracks)).strong());
        struct TrackRow {
            name: String,
            visible: bool,
            cx: f32,
            cy: f32,
            actions: usize,
            frames: usize,
            asset: String,
        }
        let track_rows: Vec<TrackRow> = pack
            .rt
            .tracks
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let live = self.state.tracks.get(i).copied().unwrap_or_default();
                let app_asset = pack.assets.get(i).and_then(|a| a.as_ref());
                let asset = app_asset
                    .map(|a| {
                        a.frames
                            .first()
                            .map(|f| format!("{}x{}", f.w, f.h))
                            .unwrap_or_else(|| "?".into())
                    })
                    .unwrap_or_else(|| tr(lang, TextKey::TrackMissing).into());
                TrackRow {
                    name: t.name.clone(),
                    visible: live.visible,
                    cx: live.cx,
                    cy: live.cy,
                    actions: t.actions.len(),
                    frames: app_asset.map(|a| a.frames.len()).unwrap_or(0),
                    asset,
                }
            })
            .collect();

        for row in &track_rows {
            ui.horizontal(|ui| {
                let color = if row.visible { GREEN } else { DIM };
                ui.label(
                    RichText::new(if row.visible {
                        tr(lang, TextKey::TrackOn)
                    } else {
                        tr(lang, TextKey::TrackOff)
                    })
                    .small()
                    .color(color),
                );
                ui.vertical(|ui| {
                    ui.label(RichText::new(&row.name).size(12.0).strong());
                    ui.label(
                        RichText::new(match lang {
                            Lang::En => format!(
                                "{} · {} actions · {} frames @ {:.0},{:.0}",
                                row.asset, row.actions, row.frames, row.cx, row.cy
                            ),
                            Lang::Ru => format!(
                                "{} · {} действ. · {} кадр. @ {:.0},{:.0}",
                                row.asset, row.actions, row.frames, row.cx, row.cy
                            ),
                        })
                        .small()
                        .color(DIM),
                    );
                });
            });
        }
        if track_rows.is_empty() {
            ui.label(
                RichText::new(tr(lang, TextKey::NoAnimTracks))
                    .color(DIM)
                    .small(),
            );
        }
    }

    fn central(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        egui::CentralPanel::default()
            .frame(
                egui::Frame::NONE
                    .fill(BG)
                    .inner_margin(egui::Margin::symmetric(14, 8)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let prev_tab = self.tab;
                    let scene_label = format!(
                        "{} ({})",
                        tr(lang, TextKey::TabScene),
                        self.scene_state.objects.len()
                    );
                    for (tab, label) in [
                        (Tab::Preview, tr(lang, TextKey::TabPreview)),
                        (Tab::SceneObjects, scene_label.as_str()),
                        (Tab::Workshop, tr(lang, TextKey::TabWorkshop)),
                        (Tab::Details, tr(lang, TextKey::TabPack)),
                        (Tab::AssetPrep, tr(lang, TextKey::TabAiStudio)),
                        (Tab::Log, tr(lang, TextKey::TabLog)),
                        (Tab::Settings, tr(lang, TextKey::TabSystem)),
                    ] {
                        if ui.selectable_label(self.tab == tab, label).clicked() {
                            self.tab = tab;
                        }
                    }
                    if prev_tab == Tab::AssetPrep
                        && self.tab != Tab::AssetPrep
                        && !self.ai_prep.is_busy()
                    {
                        self.ai_prep.unload_vram();
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if let Some(pack) = self.pack.as_ref() {
                            if !pack.rt.warnings.is_empty() {
                                let w_msg = match lang {
                                    Lang::En => format!("{} warning(s)", pack.rt.warnings.len()),
                                    Lang::Ru => {
                                        format!("предупреждений: {}", pack.rt.warnings.len())
                                    }
                                };
                                ui.colored_label(AMBER, w_msg);
                            }
                        }
                    });
                });
                ui.separator();
                match self.tab {
                    Tab::Preview => self.preview_ui(ui),
                    Tab::SceneObjects => self.scene_objects_ui(ui),
                    Tab::Workshop => self.workshop_ui(ui),
                    Tab::Details => self.details_ui(ui),
                    Tab::AssetPrep => self.asset_prep_ui(ui),
                    Tab::Log => self.log_ui(ui),
                    Tab::Settings => self.settings_ui(ui),
                }
            });
    }

    fn scene_objects_ui(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        ui.horizontal_wrapped(|ui| {
            if ui.button(tr(lang, TextKey::AddObjectBtn)).clicked() {
                let mut dialog = rfd::FileDialog::new()
                    .add_filter(
                        lang.pick(
                            "Animations & packs (*.mdaa, *.zip, *.gif, *.apng, *.png, *.webp, *.mof)",
                            "Анимации и паки (*.mdaa, *.zip, *.gif, *.apng, *.png, *.webp, *.mof)",
                        ),
                        &["mdaa", "zip", "gif", "apng", "png", "webp", "mof"],
                    )
                    .add_filter(
                        lang.pick(
                            "Animations (*.gif, *.apng, *.png, *.webp, *.mof)",
                            "Анимации (*.gif, *.apng, *.png, *.webp, *.mof)",
                        ),
                        &["gif", "apng", "png", "webp", "mof"],
                    )
                    .add_filter("All files", &["*"]);
                if let Some(dir) = self.dialog_start_dir() {
                    dialog = dialog.set_directory(dir);
                }
                if let Some(path) = dialog.pick_file() {
                    self.add_scene_object(path);
                }
            }
            if ui.button(tr(lang, TextKey::ImportSpriteSheetBtn)).clicked() {
                let mut dialog = rfd::FileDialog::new()
                    .add_filter(
                        lang.pick(
                            "Images (*.png, *.jpg, *.jpeg, *.webp)",
                            "Изображения (*.png, *.jpg, *.jpeg, *.webp)",
                        ),
                        &["png", "jpg", "jpeg", "webp"],
                    )
                    .add_filter("All files", &["*"]);
                if let Some(dir) = self.dialog_start_dir() {
                    dialog = dialog.set_directory(dir);
                }
                if let Some(path) = dialog.pick_file() {
                    self.sprite_import.path = Some(path);
                    self.sprite_import.open = true;
                }
            }
            if ui.button(tr(lang, TextKey::AddFolderBtn)).clicked() {
                let mut dialog = rfd::FileDialog::new();
                if let Some(dir) = self.dialog_start_dir() {
                    dialog = dialog.set_directory(dir);
                }
                if let Some(path) = dialog.pick_folder() {
                    self.add_scene_object(path);
                }
            }
            if let Some(cur_pack) = self.pack_path.clone() {
                if ui.button(tr(lang, TextKey::AddCurrentPackBtn)).clicked() {
                    self.add_scene_object(cur_pack);
                }
            }
            if !self.scene_state.objects.is_empty() {
                ui.separator();
                if ui.button(tr(lang, TextKey::EnableAll)).clicked() {
                    for i in 0..self.scene_state.objects.len() {
                        self.set_scene_object_enabled(i, true);
                    }
                }
                if ui.button(tr(lang, TextKey::HideAll)).clicked() {
                    for i in 0..self.scene_state.objects.len() {
                        self.set_scene_object_enabled(i, false);
                    }
                }
            }
        });
        ui.label(
            RichText::new(match lang {
                Lang::En => format!(
                    "Scene state is automatically saved to {}",
                    SceneState::path().display()
                ),
                Lang::Ru => format!(
                    "Состояние сцены автоматически сохраняется в {}",
                    SceneState::path().display()
                ),
            })
            .small()
            .color(DIM),
        );
        ui.add_space(6.0);

        if self.sprite_import.open {
            let mut commit_sprite_sheet: Option<(PathBuf, SpriteSheetParams)> = None;
            let mut close_sprite_import = false;
            ui.group(|ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(tr(lang, TextKey::SpriteSheetImportTitle))
                            .strong()
                            .color(ACCENT),
                    );
                    if let Some(p) = &self.sprite_import.path {
                        ui.label(RichText::new(short_path(p)).small().color(DIM));
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label(tr(lang, TextKey::ColsLabel));
                    ui.add(
                        egui::DragValue::new(&mut self.sprite_import.cols)
                            .range(1..=256)
                            .speed(1),
                    );
                    ui.label(tr(lang, TextKey::RowsLabel));
                    ui.add(
                        egui::DragValue::new(&mut self.sprite_import.rows)
                            .range(1..=256)
                            .speed(1),
                    );

                    let max_grid = (self.sprite_import.cols as usize)
                        .saturating_mul(self.sprite_import.rows as usize)
                        .max(1);
                    if self.sprite_import.frame_count > max_grid {
                        self.sprite_import.frame_count = max_grid;
                    }
                    ui.checkbox(
                        &mut self.sprite_import.use_frame_count,
                        tr(lang, TextKey::TotalFramesLabel),
                    );
                    if self.sprite_import.use_frame_count {
                        ui.add(
                            egui::DragValue::new(&mut self.sprite_import.frame_count)
                                .range(1..=max_grid)
                                .speed(1),
                        );
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut self.sprite_import.use_fps, tr(lang, TextKey::SetViaFps));
                    if self.sprite_import.use_fps {
                        ui.label("FPS:");
                        if ui
                            .add(
                                egui::DragValue::new(&mut self.sprite_import.fps)
                                    .range(1.0..=120.0)
                                    .speed(0.5)
                                    .fixed_decimals(1),
                            )
                            .changed()
                        {
                            self.sprite_import.delay_ms =
                                (1000.0 / self.sprite_import.fps.max(1.0)).round() as u32;
                        }
                    } else {
                        ui.label(tr(lang, TextKey::DelayMsLabel));
                        if ui
                            .add(
                                egui::DragValue::new(&mut self.sprite_import.delay_ms)
                                    .range(10..=5000)
                                    .speed(5),
                            )
                            .changed()
                        {
                            self.sprite_import.fps =
                                1000.0 / (self.sprite_import.delay_ms.max(10) as f32);
                        }
                    }

                    if let Some(path) = self.sprite_import.path.clone() {
                        if ui.button(tr(lang, TextKey::AddToScene)).clicked() {
                            let delay_ms = if self.sprite_import.use_fps {
                                (1000.0 / self.sprite_import.fps.max(1.0)).round() as u32
                            } else {
                                self.sprite_import.delay_ms
                            }
                            .max(10);
                            let frame_count = self
                                .sprite_import
                                .use_frame_count
                                .then_some(self.sprite_import.frame_count.max(1));
                            commit_sprite_sheet = Some((
                                path,
                                SpriteSheetParams {
                                    cols: self.sprite_import.cols.max(1),
                                    rows: self.sprite_import.rows.max(1),
                                    frame_count,
                                    frame_delay_ms: delay_ms,
                                },
                            ));
                            close_sprite_import = true;
                        }
                    }
                    if ui.button(tr(lang, TextKey::Cancel)).clicked() {
                        close_sprite_import = true;
                    }
                });
            });
            ui.add_space(6.0);
            if let Some((path, params)) = commit_sprite_sheet {
                self.add_sprite_sheet_object(path, params);
            }
            if close_sprite_import {
                self.sprite_import.open = false;
            }
        }

        if !self.settings.overlay_enabled
            && self.scene_state.objects.iter().any(|o| o.enabled)
        {
            ui.horizontal(|ui| {
                ui.colored_label(AMBER, tr(lang, TextKey::OverlayDisabledBanner));
                if ui.button(tr(lang, TextKey::EnableOverlayBtn)).clicked() {
                    self.settings.overlay_enabled = true;
                    self.settings.save();
                }
            });
            ui.add_space(4.0);
        }

        if self.scene_state.objects.is_empty() {
            ui.group(|ui| {
                ui.label(RichText::new(tr(lang, TextKey::NoSceneObjectsTitle)).strong());
                ui.label(
                    RichText::new(tr(lang, TextKey::NoSceneObjectsHint))
                        .small()
                        .color(DIM),
                );
            });
            return;
        }

        let mut toggle_enable: Option<(usize, bool)> = None;
        let mut toggle_pause: Option<usize> = None;
        let mut center_idx: Option<usize> = None;
        let mut remove_idx: Option<usize> = None;
        let mut save_now = false;

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let count = self.scene_state.objects.len();
                for i in 0..count {
                    let obj_id = self.scene_state.objects[i].id.clone();
                    let load_err = self
                        .scene_runtimes
                        .get(&obj_id)
                        .and_then(|rt| rt.load_error.as_deref());
                    let frame_count: usize = self
                        .scene_runtimes
                        .get(&obj_id)
                        .map(|rt| rt.rt.tracks.iter().map(|t| t.frame_count).sum())
                        .unwrap_or(0);
                    let obj = &mut self.scene_state.objects[i];

                    ui.push_id(&obj_id, |ui| {
                        ui.group(|ui| {
                            ui.horizontal(|ui| {
                                let mut enabled = obj.enabled;
                                if ui
                                    .checkbox(&mut enabled, "")
                                    .on_hover_text(tr(lang, TextKey::ToggleObjectHover))
                                    .changed()
                                {
                                    toggle_enable = Some((i, enabled));
                                }
                                ui.label(RichText::new(&obj.name).strong().size(14.0));
                                if load_err.is_some() {
                                    status_badge(ui, tr(lang, TextKey::BadgeError), RED);
                                } else if !obj.enabled {
                                    status_badge(ui, tr(lang, TextKey::BadgeHidden), DIM);
                                } else if obj.paused {
                                    status_badge(ui, tr(lang, TextKey::BadgePaused), AMBER);
                                } else {
                                    status_badge(ui, tr(lang, TextKey::BadgeActive), GREEN);
                                }
                                ui.label(
                                    RichText::new(short_path(&obj.pack_path))
                                        .small()
                                        .color(DIM),
                                )
                                .on_hover_text(obj.pack_path.display().to_string());

                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(tr(lang, TextKey::RemoveBtn))
                                                        .color(RED),
                                                )
                                                .fill(RED.gamma_multiply(0.15)),
                                            )
                                            .clicked()
                                        {
                                            remove_idx = Some(i);
                                        }
                                    },
                                );
                            });

                            ui.horizontal_wrapped(|ui| {
                                let pause_label = if obj.paused {
                                    tr(lang, TextKey::PlayBtn)
                                } else {
                                    tr(lang, TextKey::PauseBtn)
                                };
                                if ui.button(pause_label).clicked() {
                                    toggle_pause = Some(i);
                                }

                                let scale_resp = ui.add(
                                    egui::Slider::new(&mut obj.scale, 0.1..=4.0)
                                        .step_by(0.05)
                                        .text(tr(lang, TextKey::ScaleSlider)),
                                );
                                if scale_resp.drag_stopped()
                                    || (scale_resp.changed() && !scale_resp.dragged())
                                {
                                    save_now = true;
                                }

                                let speed_resp = ui.add(
                                    egui::DragValue::new(&mut obj.speed)
                                        .speed(0.05)
                                        .range(0.25..=3.0)
                                        .prefix(tr(lang, TextKey::SpeedPrefix))
                                        .suffix("x")
                                        .fixed_decimals(2),
                                );
                                if speed_resp.drag_stopped()
                                    || (speed_resp.changed() && !speed_resp.dragged())
                                {
                                    save_now = true;
                                }
                                if ui
                                    .add_enabled(
                                        (obj.speed - 1.0).abs() > 0.001,
                                        egui::Button::new("1.0x").small(),
                                    )
                                    .on_hover_text(tr(lang, TextKey::ResetSpeedHover))
                                    .clicked()
                                {
                                    obj.speed = 1.0;
                                    save_now = true;
                                }

                                if ui.button(tr(lang, TextKey::CenterOnScreenBtn)).clicked() {
                                    center_idx = Some(i);
                                }
                            });

                            ui.horizontal_wrapped(|ui| {
                                if ui
                                    .checkbox(
                                        &mut obj.click_through,
                                        tr(lang, TextKey::ClickThrough),
                                    )
                                    .changed()
                                {
                                    save_now = true;
                                }

                                ui.separator();
                                ui.label(tr(lang, TextKey::ZOrderLabel));
                                let z_resp = ui.add(
                                    egui::DragValue::new(&mut obj.z_order)
                                        .speed(1)
                                        .range(-100..=100),
                                );
                                if z_resp.changed() {
                                    self.combined_assets_dirty = true;
                                }
                                if z_resp.drag_stopped()
                                    || (z_resp.changed() && !z_resp.dragged())
                                {
                                    save_now = true;
                                }

                                ui.separator();
                                ui.label(
                                    RichText::new(match lang {
                                        Lang::En => format!(
                                            "Pos: {:.0}, {:.0}{}",
                                            obj.position[0],
                                            obj.position[1],
                                            if frame_count > 0 {
                                                format!(" · {frame_count} frames")
                                            } else {
                                                String::new()
                                            }
                                        ),
                                        Lang::Ru => format!(
                                            "Позиция: {:.0}, {:.0}{}",
                                            obj.position[0],
                                            obj.position[1],
                                            if frame_count > 0 {
                                                format!(" · {frame_count} кадр.")
                                            } else {
                                                String::new()
                                            }
                                        ),
                                    })
                                    .small()
                                    .color(DIM),
                                );
                            });

                            if let Some(err) = load_err {
                                ui.colored_label(
                                    RED,
                                    format!(
                                        "{}: {err}",
                                        lang.pick("Load error", "Ошибка загрузки")
                                    ),
                                );
                            }
                        });
                    });
                    ui.add_space(4.0);
                }
            });

        if let Some((idx, enabled)) = toggle_enable {
            self.set_scene_object_enabled(idx, enabled);
        }
        if let Some(idx) = toggle_pause {
            self.toggle_scene_object_paused(idx);
        }
        if let Some(idx) = center_idx {
            self.center_scene_object(idx);
        }
        if let Some(idx) = remove_idx {
            self.remove_scene_object(idx);
        } else if save_now {
            self.scene_state.save();
        }
    }

    fn workshop_ui(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        ui.heading("Steam Workshop");
        ui.label(
            RichText::new(tr(lang, TextKey::WorkshopSubtitle))
                .small()
                .color(DIM),
        );
        ui.add_space(8.0);

        ui.group(|ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("SteamCMD:").strong());
                if let Some(path) = &self.workshop.steamcmd_path {
                    status_badge(ui, tr(lang, TextKey::SteamCmdFound), GREEN);
                    ui.label(
                        RichText::new(path.display().to_string())
                            .small()
                            .color(DIM),
                    );
                } else {
                    status_badge(ui, tr(lang, TextKey::SteamCmdNotFound), AMBER);
                    if ui
                        .add_enabled(
                            !self.workshop.busy,
                            egui::Button::new(tr(lang, TextKey::InstallSteamCmdBtn)),
                        )
                        .on_hover_text(tr(lang, TextKey::InstallSteamCmdHover))
                        .clicked()
                    {
                        self.workshop.start_install(ui.ctx(), lang);
                    }
                }
                if ui
                    .add_enabled(
                        !self.workshop.busy,
                        egui::Button::new(tr(lang, TextKey::CheckAgainBtn)),
                    )
                    .clicked()
                {
                    self.workshop.refresh_steamcmd();
                }
            });
        });

        ui.add_space(8.0);

        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label(tr(lang, TextKey::WorkshopItemLabel));
                let item_resp = ui.add_enabled(
                    !self.workshop.busy,
                    egui::TextEdit::singleline(&mut self.workshop.item_input)
                        .desired_width(320.0)
                        .hint_text(tr(lang, TextKey::WorkshopItemHint)),
                );
                if ui
                    .add_enabled(
                        !self.workshop.busy,
                        egui::Button::new(tr(lang, TextKey::PasteBtn)),
                    )
                    .on_hover_text(tr(lang, TextKey::PasteHover))
                    .clicked()
                {
                    if let Some(clip) = crate::workshop::read_clipboard_text() {
                        self.workshop.apply_pasted_input(&clip);
                    } else {
                        self.workshop.status = tr(lang, TextKey::ClipboardEmptyErr).into();
                        self.workshop.status_is_error = true;
                    }
                }

                // Cross-layout Ctrl+V fallback (e.g. Wayland or active Russian keyboard layout)
                // using physical Key::V when egui did not receive a native Event::Paste.
                let manual_paste = !self.workshop.busy
                    && item_resp.has_focus()
                    && ui.input(|i| {
                        i.modifiers.command
                            && i.key_pressed(egui::Key::V)
                            && !i.events.iter().any(|e| matches!(e, egui::Event::Paste(_)))
                    });
                if manual_paste {
                    if let Some(clip) = crate::workshop::read_clipboard_text() {
                        self.workshop.apply_pasted_input(&clip);
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label(tr(lang, TextKey::WorkshopAppIdLabel));
                let app_resp = ui.add_enabled(
                    !self.workshop.busy,
                    egui::TextEdit::singleline(&mut self.workshop.app_id_input)
                        .desired_width(110.0)
                        .hint_text("3474900"),
                );
                let manual_app_paste = !self.workshop.busy
                    && app_resp.has_focus()
                    && ui.input(|i| {
                        i.modifiers.command
                            && i.key_pressed(egui::Key::V)
                            && !i.events.iter().any(|e| matches!(e, egui::Event::Paste(_)))
                    });
                if manual_app_paste {
                    if let Some(clip) = crate::workshop::read_clipboard_text() {
                        self.workshop.app_id_input = clip.trim().to_string();
                    }
                }

                let can_download = !self.workshop.busy && self.workshop.steamcmd_path.is_some();
                if ui
                    .add_enabled(
                        can_download,
                        egui::Button::new(RichText::new(tr(lang, TextKey::DownloadAndAddBtn)).strong()),
                    )
                    .clicked()
                {
                    self.workshop.start_download(ui.ctx(), lang);
                }
                if self.workshop.busy {
                    ui.spinner();
                }
            });
        });

        if !self.workshop.status.is_empty() {
            ui.add_space(6.0);
            let color = if self.workshop.status_is_error {
                RED
            } else if self.workshop.busy {
                ACCENT
            } else {
                GREEN
            };
            ui.colored_label(color, &self.workshop.status);
        }

        if !self.workshop.logs.is_empty() {
            ui.add_space(6.0);
            ui.label(RichText::new(tr(lang, TextKey::SteamCmdLogLabel)).small().color(DIM));
            egui::Frame::NONE
                .fill(SCREEN_BG)
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .max_height(260.0)
                        .stick_to_bottom(true)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            for line in &self.workshop.logs {
                                ui.label(
                                    RichText::new(line)
                                        .monospace()
                                        .size(11.5)
                                        .color(Color32::from_rgb(205, 212, 224)),
                                );
                            }
                        });
                });
        }
    }

    fn asset_prep_ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let pack_path = self.pack_path.clone();
        let lang = self.lang;
        let reload = match self.pack.as_mut() {
            Some(pack) => self.ai_prep.ui(
                ui,
                lang,
                self.target_format,
                pack_path.as_deref(),
                Some(&mut pack.rt),
                Some(pack.overlay_assets.as_ref()),
            ),
            None => self.ai_prep.ui(
                ui,
                lang,
                self.target_format,
                pack_path.as_deref(),
                None,
                None,
            ),
        };
        if let Some(path) = reload {
            self.load_pack(&ctx, path);
        }
    }

    fn preview_ui(&self, ui: &mut egui::Ui) {
        let lang = self.lang;
        let avail = ui.available_rect_before_wrap();
        let painter = ui.painter_at(avail);
        let Some(pack) = self.pack.as_ref() else {
            painter.text(
                avail.center(),
                Align2::CENTER_CENTER,
                tr(lang, TextKey::PreviewEmptyHint),
                FontId::proportional(16.0),
                DIM,
            );
            return;
        };

        let (wx, wy, ww, wh) = self.world_bounds();
        if ww < 2.0 || wh < 2.0 {
            return;
        }
        let scale = ((avail.width() - 36.0) / ww)
            .min((avail.height() - 36.0) / wh)
            .max(0.01);
        let origin = Pos2::new(
            avail.center().x - ww * scale / 2.0,
            avail.center().y - wh * scale / 2.0,
        );
        let world_rect = Rect::from_min_size(origin, Vec2::new(ww * scale, wh * scale));

        painter.rect_filled(world_rect, 8.0, SCREEN_BG);
        painter.rect_stroke(
            world_rect,
            8.0,
            Stroke::new(1.0, Color32::from_rgb(55, 61, 76)),
            StrokeKind::Inside,
        );

        let to_screen =
            |x: f32, y: f32| Pos2::new(origin.x + (x - wx) * scale, origin.y + (y - wy) * scale);

        // Monitor outlines.
        for monitor in &self.monitors {
            let (mx, my, mw, mh) = monitor.logical_rect();
            let rect = Rect::from_min_max(to_screen(mx, my), to_screen(mx + mw, my + mh));
            painter.rect_stroke(
                rect,
                3.0,
                Stroke::new(1.0, Color32::from_rgb(42, 47, 58)),
                StrokeKind::Inside,
            );
            painter.text(
                rect.left_bottom() + Vec2::new(4.0, -4.0),
                Align2::LEFT_BOTTOM,
                &monitor.name,
                FontId::proportional(10.0),
                Color32::from_rgb(90, 96, 110),
            );
        }

        let threshold = self.opts.threshold(&pack.rt);

        // Region rectangles.
        for (i, region) in pack.rt.regions.iter().enumerate() {
            let enabled = self.state.enabled.get(i).copied().unwrap_or(true);
            let score = self.state.scores.get(i).copied().flatten();
            let color = if !enabled {
                Color32::from_rgba_unmultiplied(120, 124, 136, 40)
            } else {
                match score {
                    Some(s) => score_color(s, threshold).gamma_multiply(0.65),
                    None => Color32::from_rgba_unmultiplied(120, 124, 136, 40),
                }
            };
            let rect = Rect::from_min_max(
                to_screen(region.x as f32, region.y as f32),
                to_screen((region.x + region.w) as f32, (region.y + region.h) as f32),
            );
            painter.rect_filled(rect, 3.0, color);
            painter.rect_stroke(
                rect,
                3.0,
                Stroke::new(1.2, color.gamma_multiply(1.5)),
                StrokeKind::Inside,
            );
            let label = match score {
                Some(s) => format!("{} {:.0}%", region_label(i, region), s * 100.0),
                None => region_label(i, region),
            };
            painter.text(
                rect.left_top() + Vec2::new(4.0, 3.0),
                Align2::LEFT_TOP,
                label,
                FontId::proportional(10.0),
                Color32::from_rgb(225, 228, 235),
            );
        }

        // Animations: live state when triggered, smooth layout preview otherwise.
        let anim_speed = self
            .settings
            .anim_speed_override
            .unwrap_or(pack.rt.anim_speed);
        let live_mode = self.state.running && self.state.active;
        let preview_now_ms = self.now_ms();
        let uv = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0));
        for (i, track) in pack.rt.tracks.iter().enumerate() {
            let (t_local, visible, cx, cy) = if live_mode {
                let live = self.state.tracks.get(i).copied().unwrap_or_default();
                let t_live = self
                    .pack_anim_started_at
                    .map(|t0| t0.elapsed().as_millis() as i64)
                    .unwrap_or(live.t_local);
                (t_live, live.visible, live.cx, live.cy)
            } else {
                let (x, y) = runtime::track_center(track, 0);
                (preview_now_ms, track.start_visible, x, y)
            };
            if !visible {
                continue;
            }
            let Some(asset) = pack.assets.get(i).and_then(|a| a.as_ref()) else {
                continue;
            };
            let Some(first) = asset.frames.first() else {
                continue;
            };
            let Some(texture) = pick_texture(ui.ctx(), asset, i, t_local, anim_speed) else {
                continue;
            };
            let w = first.w as f32 * scale * self.settings.overlay_scale;
            let h = first.h as f32 * scale * self.settings.overlay_scale;
            if w < 1.0 || h < 1.0 {
                continue;
            }
            let center = to_screen(cx, cy);
            let rect = Rect::from_center_size(center, Vec2::new(w, h));
            if let Some(ck) = track.chroma_key.filter(|c| c.enabled) {
                let (fi, _) = asset.timing.sample(t_local, anim_speed);
                if let Some(ov_frame) = pack
                    .overlay_assets
                    .get(i)
                    .and_then(|a| a.as_ref())
                    .and_then(|a| a.frame(fi))
                {
                    if let Some(rgba) = ov_frame.decompress_rgba() {
                        painter.add(egui_wgpu::Callback::new_paint_callback(
                            rect,
                            crate::platform::wgpu_renderer::ChromaSpriteCallback {
                                viewport_hash: 0,
                                track_index: i,
                                rect,
                                frame_key: (pack.asset_generation, i, fi),
                                w: ov_frame.w,
                                h: ov_frame.h,
                                rgba: Arc::from(rgba),
                                opacity: 1.0,
                                chroma: ChromaKeyParams::from(&ck),
                                target_format: self.target_format,
                            },
                        ));
                    }
                }
            } else {
                painter.image(texture.id(), rect, uv, Color32::WHITE);
            }
        }

        // Status chip.
        let (text, color) = status_label(&self.state, lang);
        let chip = Rect::from_min_size(
            avail.left_top() + Vec2::new(10.0, 8.0),
            Vec2::new(108.0, 24.0),
        );
        painter.rect_filled(chip, 6.0, color.gamma_multiply(0.18));
        painter.text(
            chip.center(),
            Align2::CENTER_CENTER,
            text,
            FontId::proportional(12.0),
            color,
        );
        if let Some(err) = &self.error {
            painter.text(
                avail.left_bottom() + Vec2::new(10.0, -10.0),
                Align2::LEFT_BOTTOM,
                err,
                FontId::proportional(12.0),
                RED,
            );
        }

        ui.allocate_rect(avail, egui::Sense::hover());
    }

    fn details_ui(&mut self, ui: &mut egui::Ui) {
        let summary = self.pack_summary();
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for line in summary.lines() {
                    ui.label(RichText::new(line).monospace().size(12.0));
                }
            });
    }

    fn log_ui(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        ui.horizontal(|ui| {
            if ui.button(tr(lang, TextKey::Clear)).clicked() {
                self.state.events.clear();
            }
            let count_txt = match lang {
                Lang::En => format!("{} events", self.state.events.len()),
                Lang::Ru => format!("событий: {}", self.state.events.len()),
            };
            ui.label(RichText::new(count_txt).small().color(DIM));
        });
        egui::ScrollArea::vertical()
            .stick_to_bottom(true)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for event in &self.state.events {
                    ui.label(RichText::new(event).monospace().size(12.0));
                }
            });
    }

    fn settings_ui(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        let pack_threshold = self
            .pack
            .as_ref()
            .map(|p| p.rt.cfg.threshold)
            .unwrap_or(0.75);
        let pack_speed = self.pack.as_ref().map(|p| p.rt.speed_mult).unwrap_or(1.0);
        let pack_anim = self.pack.as_ref().map(|p| p.rt.anim_speed).unwrap_or(1.0);

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.heading(tr(lang, TextKey::SettingsMatchingHeading));
                ui.add_space(4.0);
                optional_slider(
                    ui,
                    lang,
                    tr(lang, TextKey::SettingsOverrideThreshold),
                    &mut self.settings.threshold_override,
                    pack_threshold,
                    0.05..=1.0,
                );
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(tr(lang, TextKey::SettingsMatcherLabel));
                    let current = match self.settings.matcher.as_str() {
                        "ahash" => tr(lang, TextKey::SettingsMatcherAhash),
                        "enhanced" => tr(lang, TextKey::SettingsMatcherEnhanced),
                        "sift" => tr(lang, TextKey::SettingsMatcherSift),
                        _ => tr(lang, TextKey::SettingsMatcherPackDefault),
                    };
                    egui::ComboBox::from_id_salt("matcher")
                        .selected_text(current)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.settings.matcher,
                                "pack".to_string(),
                                tr(lang, TextKey::SettingsMatcherPackDefault),
                            );
                            ui.selectable_value(
                                &mut self.settings.matcher,
                                "ahash".to_string(),
                                tr(lang, TextKey::SettingsMatcherAhash),
                            );
                            ui.selectable_value(
                                &mut self.settings.matcher,
                                "enhanced".to_string(),
                                tr(lang, TextKey::SettingsMatcherEnhanced),
                            );
                            ui.selectable_value(
                                &mut self.settings.matcher,
                                "sift".to_string(),
                                tr(lang, TextKey::SettingsMatcherSift),
                            );
                        });
                });
                ui.label(
                    RichText::new(tr(lang, TextKey::SettingsMatcherNote))
                        .small()
                        .color(DIM),
                );

                ui.add_space(10.0);
                ui.separator();
                ui.heading(tr(lang, TextKey::SettingsTimingHeading));
                optional_slider(
                    ui,
                    lang,
                    tr(lang, TextKey::SettingsOverrideSpeed),
                    &mut self.settings.speed_override,
                    pack_speed,
                    0.1..=4.0,
                );
                optional_slider(
                    ui,
                    lang,
                    tr(lang, TextKey::SettingsOverrideAnimSpeed),
                    &mut self.settings.anim_speed_override,
                    pack_anim,
                    0.1..=4.0,
                );
                ui.add(
                    egui::Slider::new(&mut self.settings.capture_hz, 2.0..=60.0)
                        .text(tr(lang, TextKey::SettingsCaptureHz)),
                );

                ui.add_space(10.0);
                ui.separator();
                ui.heading(tr(lang, TextKey::SettingsOverlayHeading));
                ui.checkbox(
                    &mut self.settings.overlay_enabled,
                    tr(lang, TextKey::SettingsShowOverlayWindows),
                );
                ui.checkbox(
                    &mut self.settings.interactive_overlay,
                    tr(lang, TextKey::SettingsInteractiveOverlay),
                );
                ui.checkbox(
                    &mut self.settings.power_save_when_occluded,
                    tr(lang, TextKey::SettingsPowerSave),
                );
                ui.checkbox(
                    &mut self.settings.show_region_boxes,
                    tr(lang, TextKey::SettingsDrawRegionBoxes),
                );
                ui.horizontal(|ui| {
                    ui.label(tr(lang, TextKey::SettingsLayerLabel));
                    let cur_layer = if self.settings.overlay_layer.eq_ignore_ascii_case("top") {
                        "Top"
                    } else {
                        "Overlay"
                    };
                    egui::ComboBox::from_id_salt("overlay_layer")
                        .selected_text(cur_layer)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.settings.overlay_layer,
                                "overlay".to_string(),
                                tr(lang, TextKey::SettingsLayerOverlayDesc),
                            );
                            ui.selectable_value(
                                &mut self.settings.overlay_layer,
                                "top".to_string(),
                                tr(lang, TextKey::SettingsLayerTopDesc),
                            );
                        });
                });
                ui.add(
                    egui::Slider::new(&mut self.settings.overlay_opacity, 0.0..=1.0)
                        .text(tr(lang, TextKey::SettingsOpacitySlider)),
                );
                ui.add(
                    egui::Slider::new(&mut self.settings.overlay_scale, 0.2..=4.0)
                        .text(tr(lang, TextKey::SettingsAnimScaleSlider)),
                );

                let ov_status = self.overlay_host.status(&self.monitors);
                ui.label(
                    RichText::new(match lang {
                        Lang::En => format!(
                            "Backend: {} · {} surface(s)",
                            ov_status.backend_name, ov_status.surface_count
                        ),
                        Lang::Ru => format!(
                            "Бэкенд: {} · поверхностей: {}",
                            ov_status.backend_name, ov_status.surface_count
                        ),
                    })
                    .small()
                    .color(ACCENT),
                );
                if !ov_status.active_outputs.is_empty() {
                    ui.label(
                        RichText::new(format!(
                            "{}: {}",
                            lang.pick("Outputs", "Выходы"),
                            ov_status.active_outputs.join(", ")
                        ))
                        .small()
                        .color(DIM),
                    );
                }
                if let Some(err) = ov_status.last_error {
                    ui.colored_label(RED, err);
                }

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if ui.button(tr(lang, TextKey::SettingsRefreshDisplays)).clicked() {
                        self.refresh_monitors();
                    }
                    let text = if self.monitors.is_empty() {
                        tr(lang, TextKey::SettingsNoDisplays).to_string()
                    } else {
                        match lang {
                            Lang::En => format!("{} display(s)", self.monitors.len()),
                            Lang::Ru => format!("дисплеев: {}", self.monitors.len()),
                        }
                    };
                    ui.label(RichText::new(text).small().color(DIM));
                });

                ui.add_space(10.0);
                ui.separator();
                ui.heading(tr(lang, TextKey::SettingsAudioHeading));
                let audio_status = self.audio.status().err().map(str::to_string);
                ui.checkbox(
                    &mut self.settings.audio_enabled,
                    tr(lang, TextKey::SettingsEnableSfx),
                );
                ui.add(
                    egui::Slider::new(&mut self.settings.master_volume, 0.0..=1.0)
                        .text(tr(lang, TextKey::SettingsMasterVolume)),
                );
                if let Some(err) = audio_status {
                    ui.colored_label(RED, err);
                }
                if let Some(last) = &self.audio.last_played {
                    ui.label(
                        RichText::new(match lang {
                            Lang::En => {
                                format!("last: {last}  ({} played)", self.audio.play_count)
                            }
                            Lang::Ru => {
                                format!("последний: {last}  (воспроизведений: {})", self.audio.play_count)
                            }
                        })
                        .small()
                        .color(DIM),
                    );
                }

                ui.add_space(14.0);
                ui.horizontal(|ui| {
                    if ui.button(tr(lang, TextKey::SettingsSaveBtn)).clicked() {
                        self.settings.save();
                    }
                    if ui.button(tr(lang, TextKey::SettingsResetBtn)).clicked() {
                        let last = self.settings.last_pack.clone();
                        self.settings = Settings::default();
                        self.settings.last_pack = last;
                        self.settings.save();
                    }
                    if ui.button(tr(lang, TextKey::SettingsCloseOverlaysBtn)).clicked() {
                        self.settings.overlay_enabled = false;
                    }
                });

                ui.add_space(10.0);
                ui.separator();
                ui.label(RichText::new(tr(lang, TextKey::SettingsRuntimeHeading)).strong());
                ui.label(
                    RichText::new(match lang {
                        Lang::En => format!(
                            "ticks: {}   triggers: {}   sounds: {}   elapsed: {:.1}s",
                            self.state.ticks,
                            self.state.fired_count,
                            self.audio.play_count,
                            self.start.elapsed().as_secs_f64()
                        ),
                        Lang::Ru => format!(
                            "тики: {}   срабатывания: {}   звуки: {}   время: {:.1}с",
                            self.state.ticks,
                            self.state.fired_count,
                            self.audio.play_count,
                            self.start.elapsed().as_secs_f64()
                        ),
                    })
                    .small()
                    .color(DIM),
                );
            });
    }

    fn pack_summary(&self) -> String {
        let Some(pack) = self.pack.as_ref() else {
            return tr(self.lang, TextKey::NoPackLoadedDot).to_string();
        };
        let rt = &pack.rt;
        let mut out = String::new();
        let _ = writeln!(out, "name:       {}", rt.name);
        let _ = writeln!(out, "id:         {}", rt.id);
        let _ = writeln!(out, "file:       {}", rt.path.display());
        if let Some(assets) = &self.assets_path {
            let _ = writeln!(out, "assets:     {}", assets.display());
        }
        let _ = writeln!(
            out,
            "event:      fps={:.2} frames={} clip={}..{}",
            rt.fps,
            rt.frame_count,
            rt.start_index,
            rt.end_index
                .map(|v| v.to_string())
                .unwrap_or_else(|| "end".into())
        );
        let _ = writeln!(
            out,
            "matcher:    {:?}  threshold={:.2}  start_frames={}",
            rt.cfg.mode, rt.cfg.threshold, rt.cfg.start_frames
        );
        let _ = writeln!(
            out,
            "cooldown:   {} ms from {:?}",
            rt.cfg.cooldown_ms, rt.cfg.cooldown_from
        );
        let _ = writeln!(
            out,
            "release:    stop_on_mismatch={} grace={} ms",
            rt.cfg.stop_on_mismatch, rt.cfg.stop_grace_ms
        );
        let _ = writeln!(
            out,
            "references: {:?} frame={} seq_len={} seq_step={} loop_delay={} ms",
            rt.cfg.ref_mode,
            rt.cfg.ref_frame_index,
            rt.cfg.seq_len,
            rt.cfg.seq_step,
            rt.cfg.loop_delay_ms
        );
        let _ = writeln!(
            out,
            "speed:      runtime x{:.2}  animation x{:.2}",
            rt.speed_mult, rt.anim_speed
        );

        let _ = writeln!(out, "\nregions ({}):", rt.regions.len());
        for (i, r) in rt.regions.iter().enumerate() {
            let _ = writeln!(
                out,
                "  #{i:<2} {:<22} {:>5.0}x{:<5.0} @ {:>6.0},{:<6.0} frames={:<4} anchor={} seq={}",
                region_label(i, r),
                r.w,
                r.h,
                r.x,
                r.y,
                r.clip_frames,
                r.anchor.is_some(),
                r.seq.len()
            );
        }

        let _ = writeln!(out, "\ntracks ({}):", rt.tracks.len());
        for (i, t) in rt.tracks.iter().enumerate() {
            let frames = pack
                .assets
                .get(i)
                .and_then(|a| a.as_ref())
                .map(|a| a.frames.len())
                .unwrap_or(0);
            let _ = writeln!(
                out,
                "  #{i:<2} {:<22} actions={:<3} frames={:<3} start_visible={} asset={}",
                t.name,
                t.actions.len(),
                frames,
                t.start_visible,
                t.asset_source
            );
        }

        if rt.warnings.is_empty() {
            let _ = writeln!(out, "\nno warnings");
        } else {
            let _ = writeln!(out, "\nwarnings ({}):", rt.warnings.len());
            for warning in &rt.warnings {
                let _ = writeln!(out, "  - {warning}");
            }
        }
        out
    }

    fn world_bounds(&self) -> (f32, f32, f32, f32) {
        if self.monitors.is_empty() {
            return (0.0, 0.0, 1920.0, 1080.0);
        }
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for monitor in &self.monitors {
            let (x, y, w, h) = monitor.logical_rect();
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x + w);
            max_y = max_y.max(y + h);
        }
        (
            min_x,
            min_y,
            (max_x - min_x).max(1.0),
            (max_y - min_y).max(1.0),
        )
    }

    fn handle_input(&mut self, ctx: &egui::Context, now: i64) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });
        if !dropped.is_empty() {
            let mut pack_path = None;
            let mut scene_adds = Vec::new();
            let mut media_path = None;
            let mut assets_path = None;
            for path in dropped {
                if self.tab == Tab::AssetPrep && is_media_file(&path) {
                    media_path.get_or_insert(path);
                } else if looks_like_pack(&path) {
                    if self.tab == Tab::SceneObjects {
                        scene_adds.push(path);
                    } else {
                        pack_path.get_or_insert(path);
                    }
                } else {
                    assets_path.get_or_insert(path);
                }
            }

            if let Some(media) = media_path {
                self.ai_prep.set_input_file(media);
            }
            for path in scene_adds {
                self.add_scene_object(path);
            }

            let assets_changed = assets_path.is_some();
            if assets_changed {
                self.assets_path = assets_path;
                self.settings.last_assets = self
                    .assets_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned());
                self.settings.save();
            }

            let picked_pack = pack_path.is_some();
            let target = pack_path.or_else(|| self.pack_path.clone());
            if (picked_pack || assets_changed) && target.is_some() {
                if let Some(target) = target {
                    self.load_pack(ctx, target);
                }
            }
        }

        if ctx.memory(|memory| memory.focused().is_some()) {
            return;
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Space)) {
            if self.state.running {
                self.stop_runtime(now);
            } else {
                self.start_runtime(now);
            }
        }
        if ctx.input(|i| i.key_pressed(egui::Key::S)) {
            self.simulate(now);
        }
    }
}

impl eframe::App for AnimaApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.sync_settings();
        let ctx = ui.ctx().clone();
        let now = self.now_ms();

        self.handle_input(&ctx, now);
        self.pump_overlay_input(now);
        self.pump_capture(now);
        self.pump_runtime(now);
        let ai_busy = self.ai_prep.poll_background(&ctx);
        for path in self.workshop.poll() {
            if let Some(existing_idx) =
                self.scene_state.objects.iter().position(|o| o.pack_path == path)
            {
                if !self.scene_state.objects[existing_idx].enabled {
                    self.set_scene_object_enabled(existing_idx, true);
                }
            } else {
                self.add_scene_object(path);
            }
        }

        let (scene, next_overlay_delay) = self.build_overlay_scene();
        let next_frame_due = next_overlay_delay.map(|d| Instant::now() + d);
        self.overlay_host.update_scene(scene, next_frame_due);

        self.top_bar(ui);
        self.bottom_panel(ui);
        self.side_panel(ui);
        self.central(ui);
        let overlay_timers = self.overlay_host.render_viewports(&ctx, &self.monitors);
        for (viewport_id, next_frame_in) in overlay_timers {
            if let Some(next_in) = next_frame_in {
                ctx.request_repaint_after_for(next_in, viewport_id);
            }
        }

        let interval_ms = capture_interval_ms(&self.settings);
        let mut next_delay = scheduler::next_root_repaint_delay(
            self.state.running,
            interval_ms,
            next_overlay_delay,
            self.tab == Tab::Preview,
        );
        if self.tab == Tab::Preview {
            if let Some(preview_delay) = self.next_preview_frame_delay() {
                next_delay = Some(next_delay.map_or(preview_delay, |d| d.min(preview_delay)));
            }
        }
        if ai_busy || self.workshop.busy {
            let ai_poll = Duration::from_millis(50);
            next_delay = Some(next_delay.map_or(ai_poll, |d| d.min(ai_poll)));
        }
        if let Some(delay) = next_delay {
            ctx.request_repaint_after(delay);
        }
    }

    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        // Fully transparent so the deferred overlay viewports stay see-through.
        // The root window is not transparent, so it keeps its painted panels.
        [0.0, 0.0, 0.0, 0.0]
    }

    fn on_exit(&mut self) {
        self.ai_prep.unload_vram();
        self.settings.save();
        self.scene_state.save();

        // eframe 0.37 drops its `Viewports` (which own the native windows and
        // therefore the Wayland/X11 surfaces) *before* the `egui_wgpu::Painter`.
        // Vulkan then destroys swapchains for surfaces whose window is already
        // gone; on NVIDIA's driver `vkDestroySwapchainKHR` jumps through a null
        // dispatch entry and the process dies with SIGSEGV (exit code 139),
        // which crash reporters treat as an application crash. Everything we
        // need persisted has been written above, so leave the process before
        // eframe reaches that teardown path.
        log::info!("shutting down");
        use std::io::Write as _;
        let _ = std::io::stderr().flush();
        std::process::exit(0);
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

impl AnimaApp {
    fn next_preview_frame_delay(&self) -> Option<Duration> {
        let pack = self.pack.as_ref()?;
        let anim_speed = self
            .settings
            .anim_speed_override
            .unwrap_or(pack.rt.anim_speed);
        let live_mode = self.state.running && self.state.active;
        let t_ms = if live_mode {
            self.pack_anim_started_at
                .map(|t0| t0.elapsed().as_millis() as i64)
                .unwrap_or(0)
        } else {
            self.now_ms()
        };
        let mut best: Option<Duration> = None;
        for (i, tr) in pack.rt.tracks.iter().enumerate() {
            let visible = if live_mode {
                self.state.tracks.get(i).is_some_and(|l| l.visible)
            } else {
                tr.start_visible
            };
            if !visible {
                continue;
            }
            let Some(asset) = pack.assets.get(i).and_then(|a| a.as_ref()) else {
                continue;
            };
            let (_, next_ms) = asset.timing.sample(t_ms, anim_speed);
            if let Some(ms) = next_ms {
                let d = Duration::from_millis(ms);
                best = Some(best.map_or(d, |cur| cur.min(d)));
            }
        }
        best
    }
}

fn empty_state_pack() -> PackRuntime {
    PackRuntime {
        id: String::new(),
        name: String::new(),
        path: PathBuf::new(),
        cfg: MatchCfg::from_pack(&Pack::default(), &Meta::default()),
        regions: Vec::new(),
        tracks: Vec::new(),
        fps: 30.0,
        start_index: 0,
        end_index: None,
        frame_count: 0,
        speed_mult: 1.0,
        anim_speed: 1.0,
        warnings: Vec::new(),
    }
}

fn empty_state() -> LiveState {
    let rt = empty_state_pack();
    LiveState::new(&rt)
}

fn make_asset(ctx: &egui::Context, index: usize, raw: mdaa::RawAsset) -> AnimAsset {
    let frames = raw.frames;
    let delays: Vec<u32> = frames
        .iter()
        .map(|f| mdaa::normalize_frame_delay_ms(f.delay_ms))
        .collect();
    let timing = AnimTiming::from_delays(&delays);
    let mut state = AnimTextureState::default();
    if let Some(first) = frames.first() {
        let w = first.w as usize;
        let h = first.h as usize;
        if w > 0 && h > 0 && first.decompress_into(&mut state.scratch_rgba).is_ok() {
            let expected = w * h * 4;
            if state.scratch_rgba.len() >= expected {
                let image = egui::ColorImage::from_rgba_unmultiplied(
                    [w, h],
                    &state.scratch_rgba[..expected],
                );
                state.texture = Some(ctx.load_texture(
                    format!("asset{index}-live"),
                    image,
                    egui::TextureOptions::LINEAR,
                ));
                state.current_frame = Some(0);
            }
        }
    }
    AnimAsset {
        frames,
        tex_state: std::sync::Mutex::new(state),
        timing,
    }
}

fn pick_texture(
    ctx: &egui::Context,
    asset: &AnimAsset,
    index: usize,
    t_ms: i64,
    speed: f32,
) -> Option<egui::TextureHandle> {
    if asset.frames.is_empty() {
        return None;
    }
    let (idx, _) = asset.timing.sample(t_ms, speed);
    let fi = idx.min(asset.frames.len() - 1);
    let mut state = asset.tex_state.lock().ok()?;
    if state.current_frame == Some(fi) {
        if let Some(tex) = &state.texture {
            return Some(tex.clone());
        }
    }
    let frame = &asset.frames[fi];
    let w = frame.w as usize;
    let h = frame.h as usize;
    if w == 0 || h == 0 {
        return None;
    }
    let expected = w * h * 4;
    let state_ref = &mut *state;
    if frame.decompress_into(&mut state_ref.scratch_rgba).is_err()
        || state_ref.scratch_rgba.len() < expected
    {
        return None;
    }
    let image =
        egui::ColorImage::from_rgba_unmultiplied([w, h], &state_ref.scratch_rgba[..expected]);
    if let Some(tex) = &mut state_ref.texture {
        tex.set(image, egui::TextureOptions::LINEAR);
    } else {
        state_ref.texture = Some(ctx.load_texture(
            format!("asset{index}-live"),
            image,
            egui::TextureOptions::LINEAR,
        ));
    }
    state_ref.current_frame = Some(fi);
    state_ref.texture.clone()
}

fn compute_scores(
    rt: &PackRuntime,
    state: &LiveState,
    mode: ScoreMode,
    step: usize,
    frames: &[AnyResult<mdaa::RgbFrame>],
) -> Vec<Option<f32>> {
    rt.regions
        .iter()
        .enumerate()
        .map(|(i, region)| {
            if !state.enabled.get(i).copied().unwrap_or(true) {
                return None;
            }
            let frame = frames.get(i).and_then(|r| r.as_ref().ok())?;
            match rt.cfg.ref_mode {
                RefMode::Anchor => region
                    .anchor
                    .as_ref()
                    .map(|anchor| matcher::score(&frame.data, frame.w, frame.h, anchor, mode)),
                RefMode::Sequencer => {
                    if region.seq.is_empty() {
                        return None;
                    }
                    let si = step.min(region.seq.len() - 1);
                    Some(matcher::score(
                        &frame.data,
                        frame.w,
                        frame.h,
                        &region.seq[si],
                        mode,
                    ))
                }
            }
        })
        .collect()
}

fn capture_interval_ms(settings: &Settings) -> i64 {
    let hz = settings.capture_hz.clamp(1.0, 60.0);
    (1000.0 / hz).round().max(16.0) as i64
}

fn score_color(score: f32, threshold: f32) -> Color32 {
    if score >= threshold {
        GREEN
    } else if score >= threshold * 0.85 {
        AMBER
    } else {
        RED
    }
}

fn status_label(state: &LiveState, lang: Lang) -> (&'static str, Color32) {
    if !state.running {
        (tr(lang, TextKey::StatusStopped), DIM)
    } else if state.active {
        (tr(lang, TextKey::StatusTriggered), GREEN)
    } else if state.trigger_ok_count > 0 {
        (tr(lang, TextKey::StatusDetecting), AMBER)
    } else {
        (tr(lang, TextKey::StatusArmed), ACCENT)
    }
}

fn status_badge(ui: &mut egui::Ui, text: &str, color: Color32) {
    egui::Frame::NONE
        .fill(color.gamma_multiply(0.18))
        .corner_radius(6.0)
        .inner_margin(egui::Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(text).strong().size(11.0).color(color));
        });
}

fn optional_slider(
    ui: &mut egui::Ui,
    lang: Lang,
    label: &str,
    value: &mut Option<f32>,
    default: f32,
    range: std::ops::RangeInclusive<f32>,
) {
    ui.horizontal(|ui| {
        let mut enabled = value.is_some();
        if ui.checkbox(&mut enabled, label).changed() {
            *value = if enabled { Some(default) } else { None };
        }
        match value {
            Some(v) => {
                ui.add(egui::Slider::new(v, range).show_value(true));
            }
            None => {
                ui.label(
                    RichText::new(format!(
                        "{}: {default:.2}",
                        lang.pick("pack", "из пака")
                    ))
                    .small()
                    .color(DIM),
                );
            }
        }
    });
}

/// Short label for a pack/assets path in the toolbar.
fn short_path(path: &std::path::Path) -> String {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    // Keep the header bar from growing with long archive names.
    const MAX: usize = 22;
    if name.chars().count() <= MAX {
        name
    } else {
        let head: String = name.chars().take(MAX - 1).collect();
        format!("{head}…")
    }
}

/// A dropped path is a pack when it is a `.mdaa` archive, an animated APNG
/// (`.apng` or `.png` with an `acTL` animation control chunk), a `.zip` (or
/// any non-media archive) containing `pack.json`, or a folder with a
/// (possibly wrapped) `pack.json`.  Everything else is treated as an extra
/// assets source.
fn looks_like_pack(path: &std::path::Path) -> bool {
    if path.is_dir() {
        return dir_has_pack(path, 1);
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if matches!(ext.as_str(), "mdaa" | "mof" | "gif" | "webp") {
        return true;
    }
    if ext == "apng" || ext == "png" {
        return anima_ai::is_animated_apng_file(path);
    }
    if is_media_ext(&ext) {
        return false;
    }
    zip_has_pack_json(path)
}

fn is_media_file(path: &std::path::Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    is_media_ext(&ext)
}

fn is_media_ext(ext: &str) -> bool {
    matches!(
        ext,
        "gif"
            | "png"
            | "apng"
            | "webp"
            | "jpg"
            | "jpeg"
            | "bmp"
            | "tif"
            | "tiff"
            | "mp4"
            | "m4v"
            | "webm"
            | "mov"
            | "mkv"
            | "avi"
            | "ogv"
            | "mpg"
            | "mpeg"
            | "wav"
            | "mp3"
            | "ogg"
            | "oga"
            | "flac"
            | "m4a"
            | "aac"
    )
}

fn zip_has_pack_json(path: &std::path::Path) -> bool {
    let Ok(file) = std::fs::File::open(path) else {
        return false;
    };
    let Ok(zip) = zip::ZipArchive::new(file) else {
        return false;
    };
    (0..zip.len()).any(|i| {
        zip.name_for_index(i)
            .and_then(|name| name.ok())
            .map(|name| {
                let name = name.replace('\\', "/");
                name == "pack.json" || name.ends_with("/pack.json")
            })
            .unwrap_or(false)
    })
}

fn dir_has_pack(dir: &std::path::Path, depth: usize) -> bool {
    if dir.join("pack.json").is_file() {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        entry.file_type().map(|t| t.is_dir()).unwrap_or(false)
            && dir_has_pack(&entry.path(), depth - 1)
    })
}

fn region_label(index: usize, region: &runtime::RegionRuntime) -> String {
    if region.name.is_empty() {
        format!("region {index}")
    } else {
        region.name.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looks_like_pack_accepts_animated_apng_and_rejects_static_png() {
        let dir = std::env::temp_dir().join(format!("anima-app-apng-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let apng_path = dir.join("pet.apng");
        let anim_png_path = dir.join("pet.png");
        let static_png_path = dir.join("static.png");

        let mut anim_bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut anim_bytes, 2, 2);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_animated(2, 0).unwrap();
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(&[255, 0, 0, 255].repeat(4)).unwrap();
            writer.write_image_data(&[0, 255, 0, 255].repeat(4)).unwrap();
            writer.finish().unwrap();
        }
        let mut static_bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut static_bytes, 2, 2);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(&[255, 0, 0, 255].repeat(4)).unwrap();
            writer.finish().unwrap();
        }

        std::fs::write(&apng_path, &anim_bytes).unwrap();
        std::fs::write(&anim_png_path, &anim_bytes).unwrap();
        std::fs::write(&static_png_path, &static_bytes).unwrap();

        assert!(looks_like_pack(&apng_path));
        assert!(looks_like_pack(&anim_png_path));
        assert!(!looks_like_pack(&static_png_path));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
