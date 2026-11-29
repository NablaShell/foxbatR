//! `wgpu`-backed `egui` deferred viewport overlay fallback.
//!
//! Used on Windows (with `windows_overlay` Win32 styles + DirectComposition),
//! X11, macOS, and Wayland compositors without `wlr-layer-shell` (e.g. GNOME).

#[cfg(target_os = "windows")]
use std::collections::HashMap;
use std::hash::{Hash as _, Hasher as _};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Stroke, StrokeKind, Vec2};

use crate::capture::MonitorInfo;

use super::mask::hit_test_scene;
use super::wgpu_renderer::ChromaSpriteCallback;
use super::{
    MouseButton, OverlayAssetFrames, OverlayBackendStatus, OverlayInputEvent, OverlayLayer,
    OverlayScene,
};

#[derive(Default)]
struct ViewportInputState {
    hovered_track: Option<usize>,
    pressed: Option<(usize, MouseButton, Pos2)>,
    last_pointer_global: Option<Pos2>,
    last_passthrough: Option<bool>,
    #[cfg(target_os = "windows")]
    hwnd_cache: HashMap<usize, isize>,
}

pub struct ViewportFallbackBackend {
    shared_scene: Arc<Mutex<OverlayScene>>,
    shared_assets: Arc<Mutex<Arc<Vec<Option<OverlayAssetFrames>>>>>,
    asset_generation: Arc<std::sync::atomic::AtomicU64>,
    input_state: Arc<Mutex<ViewportInputState>>,
    input_tx: Sender<OverlayInputEvent>,
    target_format: wgpu::TextureFormat,
    last_scene_hash: u64,
    last_repaint_due: Option<Instant>,
    reason: String,
}

impl ViewportFallbackBackend {
    pub fn new(
        target_format: wgpu::TextureFormat,
        input_tx: Sender<OverlayInputEvent>,
        reason: String,
    ) -> Self {
        Self {
            shared_scene: Arc::new(Mutex::new(OverlayScene::default())),
            shared_assets: Arc::new(Mutex::new(Arc::new(Vec::new()))),
            asset_generation: Arc::new(std::sync::atomic::AtomicU64::new(1)),
            input_state: Arc::new(Mutex::new(ViewportInputState::default())),
            input_tx,
            target_format,
            last_scene_hash: 0,
            last_repaint_due: None,
            reason,
        }
    }

    pub fn set_assets(&mut self, assets: Arc<Vec<Option<OverlayAssetFrames>>>) {
        if let Ok(mut g) = self.shared_assets.lock() {
            *g = assets;
            self.asset_generation
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    pub fn update_scene(&mut self, scene: OverlayScene, next_frame_due: Option<Instant>) {
        self.last_repaint_due = next_frame_due;
        if let Ok(mut g) = self.shared_scene.lock() {
            *g = scene;
        }
    }

    pub fn status(&self, monitors: &[MonitorInfo]) -> OverlayBackendStatus {
        let name = if cfg!(target_os = "windows") {
            "DirectComposition wgpu Viewport (Windows)".to_string()
        } else {
            format!("wgpu Viewport Fallback ({})", self.reason)
        };
        OverlayBackendStatus {
            backend_name: name,
            native_layer_shell: false,
            surface_count: monitors.len(),
            active_outputs: monitors
                .iter()
                .map(|m| format!("{} ({}x{} @{:.2}x)", m.name, m.w, m.h, m.scale))
                .collect(),
            last_error: None,
        }
    }

    pub fn render_viewports(
        &mut self,
        ctx: &egui::Context,
        monitors: &[MonitorInfo],
    ) -> Vec<(egui::ViewportId, Option<Duration>)> {
        let mut scene_guard = match self.shared_scene.lock() {
            Ok(g) => g.clone(),
            Err(_) => return Vec::new(),
        };
        if !scene_guard.has_visible_content() || monitors.is_empty() {
            self.last_scene_hash = 0;
            return Vec::new();
        }

        let assets_snapshot = match self.shared_assets.lock() {
            Ok(g) => Arc::clone(&g),
            Err(_) => return Vec::new(),
        };

        let now = Instant::now();
        for track in &mut scene_guard.tracks {
            if let Some(asset) = track
                .asset_index
                .and_then(|idx| assets_snapshot.get(idx))
                .and_then(|a| a.as_ref())
            {
                let (fi, _) = track.resolve_frame(asset, now);
                track.frame_index = fi;
            }
        }

        let scene_hash = hash_scene(&scene_guard);
        let timer_due = self
            .last_repaint_due
            .is_some_and(|deadline| now >= deadline);
        let should_repaint = scene_hash != self.last_scene_hash || timer_due;
        self.last_scene_hash = scene_hash;

        let any_interactive = scene_guard.tracks.iter().any(|t| {
            t.visible
                && !t.click_through
                && (scene_guard.interactive_mode || t.interactive || t.draggable)
        });

        let mut scheduled = Vec::with_capacity(monitors.len());

        for (i, monitor) in monitors.iter().enumerate() {
            let (x, y, w, h) = monitor.logical_rect();
            if w < 2.0 || h < 2.0 {
                continue;
            }

            let monitor_rect = Rect::from_min_size(Pos2::new(x, y), Vec2::new(w, h));
            let mut monitor_next_in: Option<Duration> = None;
            for track in &scene_guard.tracks {
                if !track.visible || track.paused || track.w < 1.0 || track.h < 1.0 {
                    continue;
                }
                let tr_rect = Rect::from_center_size(
                    Pos2::new(track.cx, track.cy),
                    Vec2::new(track.w, track.h),
                );
                if !monitor_rect.intersects(tr_rect) {
                    continue;
                }
                if let Some(asset) = track
                    .asset_index
                    .and_then(|idx| assets_snapshot.get(idx))
                    .and_then(|a| a.as_ref())
                {
                    let (_, next_in) = track.resolve_frame(asset, now);
                    if let Some(d) = next_in {
                        monitor_next_in = Some(monitor_next_in.map_or(d, |cur| cur.min(d)));
                    }
                }
            }

            let title = format!("Anima Runner overlay · {}", monitor.name);
            let mut builder = egui::ViewportBuilder::default()
                .with_title(title.clone())
                .with_position([x, y])
                .with_inner_size([w, h])
                .with_transparent(true)
                .with_decorations(false)
                .with_has_shadow(false)
                .with_mouse_passthrough(!any_interactive)
                .with_taskbar(false)
                .with_resizable(false)
                .with_active(false)
                .with_close_button(false);
            builder = match scene_guard.layer {
                OverlayLayer::Overlay | OverlayLayer::Top => builder.with_always_on_top(),
            };

            let id = egui::ViewportId::from_hash_of(("anima-overlay", i));
            let shared_scene = Arc::clone(&self.shared_scene);
            let shared_assets = Arc::clone(&self.shared_assets);
            let gen_ref = Arc::clone(&self.asset_generation);
            let input_state = Arc::clone(&self.input_state);
            let input_tx = self.input_tx.clone();
            let target_format = self.target_format;
            let origin = (x, y);
            let vp_hash = i as u64;
            let mon_scale = monitor.scale;

            ctx.show_viewport_deferred(id, builder, move |ui, _class| {
                let mut snapshot = match shared_scene.lock() {
                    Ok(g) => g.clone(),
                    Err(_) => return,
                };
                if !snapshot.has_visible_content() {
                    return;
                }
                let assets = match shared_assets.lock() {
                    Ok(g) => Arc::clone(&g),
                    Err(_) => return,
                };
                let generation = gen_ref.load(std::sync::atomic::Ordering::Relaxed);
                let cb_now = Instant::now();

                let mut cb_next_in: Option<Duration> = None;
                for track in &mut snapshot.tracks {
                    if let Some(asset) = track
                        .asset_index
                        .and_then(|idx| assets.get(idx))
                        .and_then(|a| a.as_ref())
                    {
                        let (fi, next_in) = track.resolve_frame(asset, cb_now);
                        track.frame_index = fi;
                        if track.visible && !track.paused && track.w >= 1.0 && track.h >= 1.0 {
                            if let Some(d) = next_in {
                                cb_next_in = Some(cb_next_in.map_or(d, |cur| cur.min(d)));
                            }
                        }
                    }
                }

                // Interactive pointer hit-testing + dynamic passthrough.
                process_viewport_pointer(
                    ui,
                    origin,
                    &snapshot,
                    &assets,
                    &input_state,
                    &input_tx,
                    i,
                    &title,
                    mon_scale,
                );

                egui::CentralPanel::no_frame().show(ui, |ui| {
                    let painter = ui.painter().clone();
                    let clip = ui.max_rect();
                    let tint = Color32::from_white_alpha((snapshot.opacity * 255.0) as u8);
                    let uv = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0));

                    for track in &snapshot.tracks {
                        if !track.visible || track.w < 1.0 || track.h < 1.0 {
                            continue;
                        }
                        let Some(asset_idx) = track.asset_index else {
                            continue;
                        };
                        let Some(asset) = assets.get(asset_idx).and_then(|a| a.as_ref()) else {
                            continue;
                        };
                        let Some(frame) = asset.frame(track.frame_index) else {
                            continue;
                        };
                        let center = Pos2::new(track.cx - origin.0, track.cy - origin.1);
                        let rect = Rect::from_center_size(center, Vec2::new(track.w, track.h));
                        if !clip.intersects(rect) {
                            continue;
                        }

                        if let Some(chroma) = track.chroma_key.filter(|c| c.enabled) {
                            if let Some(rgba) = frame.decompress_rgba() {
                                painter.add(egui_wgpu::Callback::new_paint_callback(
                                    rect,
                                    ChromaSpriteCallback {
                                        viewport_hash: vp_hash,
                                        track_index: track.track_index,
                                        rect,
                                        frame_key: (generation, asset_idx, track.frame_index),
                                        w: frame.w,
                                        h: frame.h,
                                        rgba: Arc::from(rgba),
                                        opacity: snapshot.opacity,
                                        chroma,
                                        target_format,
                                    },
                                ));
                            }
                        } else if let Some(tex) =
                            asset.egui_texture(ui.ctx(), generation, asset_idx, track.frame_index)
                        {
                            painter.image(tex.id(), rect, uv, tint);
                        }
                    }

                    if snapshot.show_regions {
                        for region in &snapshot.regions {
                            let min = Pos2::new(region.x - origin.0, region.y - origin.1);
                            let rect = Rect::from_min_size(min, Vec2::new(region.w, region.h));
                            let color = if !region.enabled {
                                Color32::from_rgba_unmultiplied(160, 160, 170, 90)
                            } else if region.passed {
                                Color32::from_rgba_unmultiplied(92, 220, 140, 80)
                            } else {
                                Color32::from_rgba_unmultiplied(255, 110, 110, 60)
                            };
                            painter.rect_filled(rect, 4.0, color);
                            painter.rect_stroke(
                                rect,
                                4.0,
                                Stroke::new(1.5, color.gamma_multiply(1.4)),
                                StrokeKind::Inside,
                            );
                            painter.text(
                                rect.left_top() + Vec2::new(4.0, 4.0),
                                Align2::LEFT_TOP,
                                &region.name,
                                FontId::proportional(11.0),
                                Color32::WHITE,
                            );
                        }
                    }
                });

                if let Some(next_in) = cb_next_in {
                    ui.ctx().request_repaint_after_for(next_in, id);
                }
            });

            // Stage 2 energy saving: repaint deferred overlay ONLY when visuals
            // changed or the next animation frame deadline has arrived.
            if should_repaint {
                ctx.request_repaint_of(id);
            }
            scheduled.push((id, monitor_next_in));
        }

        scheduled
    }
}

#[allow(clippy::too_many_arguments)]
fn process_viewport_pointer(
    ui: &egui::Ui,
    origin: (f32, f32),
    scene: &OverlayScene,
    assets: &[Option<OverlayAssetFrames>],
    input_state: &Arc<Mutex<ViewportInputState>>,
    input_tx: &Sender<OverlayInputEvent>,
    monitor_idx: usize,
    title: &str,
    monitor_scale: f32,
) {
    let pointer_pos = ui.input(|i| i.pointer.latest_pos());
    let primary_down = ui.input(|i| i.pointer.primary_pressed());
    let primary_up = ui.input(|i| i.pointer.primary_released());
    let secondary_down = ui.input(|i| i.pointer.secondary_pressed());
    let secondary_up = ui.input(|i| i.pointer.secondary_released());

    let Ok(mut st) = input_state.lock() else {
        return;
    };

    #[cfg(target_os = "windows")]
    {
        let hwnd = *st.hwnd_cache.entry(monitor_idx).or_insert_with(|| {
            super::windows_overlay::find_process_window_by_title(title).unwrap_or(0)
        });
        if hwnd != 0 {
            let passthrough = super::windows_overlay::sync_dynamic_passthrough(
                hwnd,
                scene,
                assets,
                monitor_scale,
            );
            st.last_passthrough = Some(passthrough);
        }
    }
    #[cfg(not(target_os = "windows"))]
    let _ = (monitor_idx, title, monitor_scale);

    if let Some(local) = pointer_pos {
        let global = Pos2::new(origin.0 + local.x, origin.1 + local.y);
        let hit = hit_test_scene(scene, assets, global.x, global.y);

        #[cfg(not(target_os = "windows"))]
        {
            let passthrough = hit.is_none() && st.pressed.is_none();
            if st.last_passthrough != Some(passthrough) {
                st.last_passthrough = Some(passthrough);
                ui.ctx()
                    .send_viewport_cmd(egui::ViewportCommand::MousePassthrough(passthrough));
            }
        }

        if hit != st.hovered_track {
            if let Some(prev) = st.hovered_track.take() {
                let _ = input_tx.send(OverlayInputEvent::HoverLeave { track: prev });
            }
            if let Some(next) = hit {
                st.hovered_track = Some(next);
                let _ = input_tx.send(OverlayInputEvent::HoverEnter {
                    track: next,
                    x: global.x,
                    y: global.y,
                });
            }
        }

        if primary_down {
            if let Some(tr) = hit {
                st.pressed = Some((tr, MouseButton::Left, global));
                let _ = input_tx.send(OverlayInputEvent::PointerDown {
                    track: tr,
                    button: MouseButton::Left,
                    x: global.x,
                    y: global.y,
                });
            }
        }
        if secondary_down {
            if let Some(tr) = hit {
                st.pressed = Some((tr, MouseButton::Right, global));
                let _ = input_tx.send(OverlayInputEvent::PointerDown {
                    track: tr,
                    button: MouseButton::Right,
                    x: global.x,
                    y: global.y,
                });
            }
        }

        if let (Some((tr, MouseButton::Left, _)), Some(prev)) = (st.pressed, st.last_pointer_global)
        {
            let dx = global.x - prev.x;
            let dy = global.y - prev.y;
            if dx.abs() > 0.01 || dy.abs() > 0.01 {
                let _ = input_tx.send(OverlayInputEvent::DragMove { track: tr, dx, dy });
            }
        }

        if primary_up {
            if let Some((tr, MouseButton::Left, _)) = st.pressed.take() {
                let _ = input_tx.send(OverlayInputEvent::PointerUp {
                    track: tr,
                    button: MouseButton::Left,
                    x: global.x,
                    y: global.y,
                });
            }
        }
        if secondary_up {
            if let Some((tr, MouseButton::Right, _)) = st.pressed.take() {
                let _ = input_tx.send(OverlayInputEvent::PointerUp {
                    track: tr,
                    button: MouseButton::Right,
                    x: global.x,
                    y: global.y,
                });
            }
        }

        st.last_pointer_global = Some(global);
    } else {
        if let Some(prev) = st.hovered_track.take() {
            let _ = input_tx.send(OverlayInputEvent::HoverLeave { track: prev });
        }
        st.last_pointer_global = None;
        #[cfg(not(target_os = "windows"))]
        {
            let any_interactive = scene.enabled
                && scene.tracks.iter().any(|t| {
                    t.visible
                        && !t.click_through
                        && (scene.interactive_mode || t.interactive || t.draggable)
                });
            if !any_interactive && st.last_passthrough != Some(true) {
                st.last_passthrough = Some(true);
                ui.ctx()
                    .send_viewport_cmd(egui::ViewportCommand::MousePassthrough(true));
            }
        }
    }
}

fn hash_scene(scene: &OverlayScene) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    scene.enabled.hash(&mut h);
    scene.opacity.to_bits().hash(&mut h);
    scene.show_regions.hash(&mut h);
    scene.interactive_mode.hash(&mut h);
    scene.layer.hash(&mut h);
    scene.tracks.len().hash(&mut h);
    for t in &scene.tracks {
        t.track_index.hash(&mut h);
        t.visible.hash(&mut h);
        t.interactive.hash(&mut h);
        t.draggable.hash(&mut h);
        t.click_through.hash(&mut h);
        t.paused.hash(&mut h);
        t.cx.to_bits().hash(&mut h);
        t.cy.to_bits().hash(&mut h);
        t.w.to_bits().hash(&mut h);
        t.h.to_bits().hash(&mut h);
        t.asset_index.hash(&mut h);
        t.frame_index.hash(&mut h);
        if let Some(ck) = t.chroma_key {
            ck.enabled.hash(&mut h);
            ck.color[0].to_bits().hash(&mut h);
            ck.color[1].to_bits().hash(&mut h);
            ck.color[2].to_bits().hash(&mut h);
            ck.similarity.to_bits().hash(&mut h);
            ck.smoothness.to_bits().hash(&mut h);
            ck.despill.to_bits().hash(&mut h);
        }
    }
    if scene.show_regions {
        scene.regions.len().hash(&mut h);
        for r in &scene.regions {
            r.x.to_bits().hash(&mut h);
            r.y.to_bits().hash(&mut h);
            r.w.to_bits().hash(&mut h);
            r.h.to_bits().hash(&mut h);
            r.enabled.hash(&mut h);
            r.passed.hash(&mut h);
        }
    }
    h.finish()
}
