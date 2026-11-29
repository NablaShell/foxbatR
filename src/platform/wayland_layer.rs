//! Native Linux Wayland overlay backend using `smithay-client-toolkit`
//! (`zwlr_layer_shell_v1`) and `wgpu`.
//!
//! Creates one `LayerSurface` per `wl_output` on `Layer::Overlay` (or
//! `Layer::Top`), binds `wp_viewporter` + `wp_fractional_scale_manager_v1`
//! when available for crisp fractional DPI rendering, updates
//! `wl_surface::set_input_region` dynamically from sprite alpha contours, and
//! renders on a `calloop` timer only when frames/positions actually change.

use std::ptr::NonNull;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use eframe::egui;
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, RawDisplayHandle, RawWindowHandle,
    WaylandDisplayHandle, WaylandWindowHandle,
};
use smithay_client_toolkit::{
    compositor::{CompositorHandler, CompositorState, Region},
    delegate_compositor, delegate_layer, delegate_output, delegate_pointer, delegate_registry,
    delegate_seat,
    output::{OutputHandler, OutputInfo, OutputState},
    reexports::{
        calloop::{
            channel::{self, Channel, Event as ChannelEvent, Sender as CalloopSender},
            timer::{TimeoutAction, Timer},
            EventLoop, LoopHandle, RegistrationToken,
        },
        calloop_wayland_source::WaylandSource,
        protocols::wp::{
            fractional_scale::v1::client::{
                wp_fractional_scale_manager_v1::{self, WpFractionalScaleManagerV1},
                wp_fractional_scale_v1::{self, WpFractionalScaleV1},
            },
            viewporter::client::{
                wp_viewport::{self, WpViewport},
                wp_viewporter::{self, WpViewporter},
            },
        },
    },
    registry::{ProvidesRegistryState, RegistryState},
    registry_handlers,
    seat::{
        pointer::{
            PointerEvent, PointerEventKind, PointerHandler, BTN_LEFT, BTN_MIDDLE, BTN_RIGHT,
        },
        Capability, SeatHandler, SeatState,
    },
    shell::{
        wlr_layer::{
            Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface,
            LayerSurfaceConfigure,
        },
        WaylandSurface,
    },
};
use wayland_client::{
    globals::registry_queue_init,
    protocol::{wl_output, wl_pointer, wl_seat, wl_surface},
    Connection, Dispatch, Proxy, QueueHandle,
};

use super::mask::{build_input_rects_for_surface, hit_test_scene, InputRect};
use super::wgpu_renderer::WgpuOverlayRenderer;
use super::{
    MouseButton, OverlayAssetFrames, OverlayBackendStatus, OverlayInputEvent, OverlayLayer,
    OverlayScene,
};

pub enum OverlayCmd {
    SetAssets(Arc<Vec<Option<OverlayAssetFrames>>>),
    UpdateScene {
        scene: OverlayScene,
        next_frame_due: Option<Instant>,
    },
    Shutdown,
}

pub struct WaylandLayerBackend {
    cmd_tx: CalloopSender<OverlayCmd>,
    status: Arc<std::sync::Mutex<OverlayBackendStatus>>,
    thread: Option<JoinHandle<()>>,
}

impl WaylandLayerBackend {
    /// Attempt to start the native Wayland `wlr-layer-shell` overlay backend.
    ///
    /// Returns `Err` on X11, when `WINIT_UNIX_BACKEND=x11`, or on Wayland
    /// compositors without `zwlr_layer_shell_v1` (e.g. pure GNOME).
    pub fn try_start(egui_ctx: egui::Context, input_tx: Sender<OverlayInputEvent>) -> Result<Self> {
        if std::env::var_os("WAYLAND_DISPLAY").is_none() {
            return Err(anyhow!("WAYLAND_DISPLAY is not set"));
        }
        if std::env::var("WINIT_UNIX_BACKEND")
            .map(|v| v.eq_ignore_ascii_case("x11"))
            .unwrap_or(false)
        {
            return Err(anyhow!("WINIT_UNIX_BACKEND=x11 forces X11 fallback"));
        }

        let conn = Connection::connect_to_env().context("connect to Wayland display")?;
        let (globals, mut event_queue) =
            registry_queue_init::<WaylandState>(&conn).context("init Wayland registry")?;
        let qh = event_queue.handle();

        let compositor =
            CompositorState::bind(&globals, &qh).context("wl_compositor unavailable")?;
        let layer_shell =
            LayerShell::bind(&globals, &qh).context("zwlr_layer_shell_v1 unavailable")?;
        let output_state = OutputState::new(&globals, &qh);
        let seat_state = SeatState::new(&globals, &qh);
        let viewporter = globals.bind::<WpViewporter, _, _>(&qh, 1..=1, ()).ok();
        let fractional_scale = globals
            .bind::<WpFractionalScaleManagerV1, _, _>(&qh, 1..=1, ())
            .ok();

        let display_ref = WaylandDisplayRef(
            NonNull::new(conn.backend().display_ptr().cast()).context("null wl_display pointer")?,
        );
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            flags: wgpu::InstanceFlags::from_build_config().with_env(),
            backend_options: wgpu::BackendOptions::from_env_or_default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            display: Some(Box::new(display_ref.clone())),
        });

        let (cmd_tx, cmd_rx) = channel::channel::<OverlayCmd>();
        let status = Arc::new(std::sync::Mutex::new(OverlayBackendStatus {
            backend_name: "Wayland wlr-layer-shell (wgpu)".to_string(),
            native_layer_shell: true,
            surface_count: 0,
            active_outputs: Vec::new(),
            last_error: None,
        }));

        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<()>>(1);
        let status_bg = Arc::clone(&status);

        let thread = std::thread::Builder::new()
            .name("anima-wayland-overlay".to_string())
            .spawn(move || {
                let mut event_loop: EventLoop<WaylandState> = match EventLoop::try_new() {
                    Ok(ev) => ev,
                    Err(err) => {
                        let _ = ready_tx.send(Err(anyhow!("calloop init failed: {err}")));
                        return;
                    }
                };
                let loop_handle = event_loop.handle();

                let mut state = WaylandState {
                    qh: qh.clone(),
                    loop_handle: loop_handle.clone(),
                    registry_state: RegistryState::new(&globals),
                    compositor,
                    layer_shell,
                    output_state,
                    seat_state,
                    viewporter,
                    fractional_scale,
                    pointer: None,
                    instance,
                    display_ref,
                    adapter: None,
                    target_format: wgpu::TextureFormat::Bgra8Unorm,
                    renderer: None,
                    premultiplied_alpha: true,
                    surfaces: Vec::new(),
                    scene: OverlayScene::default(),
                    assets: Arc::new(Vec::new()),
                    egui_ctx,
                    input_tx,
                    status: status_bg,
                    timer_token: None,
                    next_frame_due: None,
                    hovered_track: None,
                    pressed: None,
                    last_pointer_global: None,
                    exit: false,
                };

                // Two roundtrips ensure xdg_output logical sizes/positions arrive before mapping.
                let _ = event_queue.roundtrip(&mut state);
                let _ = event_queue.roundtrip(&mut state);
                state.sync_outputs();
                state.update_status();

                if let Err(err) = WaylandSource::new(conn, event_queue).insert(loop_handle.clone())
                {
                    let _ = ready_tx.send(Err(anyhow!("insert WaylandSource: {err:?}")));
                    return;
                }
                if let Err(err) = insert_cmd_source(&loop_handle, cmd_rx) {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
                let _ = ready_tx.send(Ok(()));

                while !state.exit {
                    if let Err(err) = event_loop.dispatch(None, &mut state) {
                        log::error!("wayland overlay event loop error: {err}");
                        break;
                    }
                    state.flush_dirty_surfaces();
                }

                for mon in &mut state.surfaces {
                    mon.wgpu_surface.take();
                }
                state.surfaces.clear();
            })
            .context("spawn anima-wayland-overlay thread")?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                cmd_tx,
                status,
                thread: Some(thread),
            }),
            Ok(Err(err)) => {
                let _ = thread.join();
                Err(err)
            }
            Err(err) => {
                let _ = thread.join();
                Err(anyhow!(
                    "wayland overlay thread exited during startup: {err}"
                ))
            }
        }
    }

    pub fn send_assets(&self, assets: Arc<Vec<Option<OverlayAssetFrames>>>) {
        let _ = self.cmd_tx.send(OverlayCmd::SetAssets(assets));
    }

    pub fn update_scene(&self, scene: OverlayScene, next_frame_due: Option<Instant>) {
        let _ = self.cmd_tx.send(OverlayCmd::UpdateScene {
            scene,
            next_frame_due,
        });
    }

    pub fn status(&self) -> OverlayBackendStatus {
        self.status.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

impl Drop for WaylandLayerBackend {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(OverlayCmd::Shutdown);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn insert_cmd_source(
    loop_handle: &LoopHandle<'static, WaylandState>,
    cmd_rx: Channel<OverlayCmd>,
) -> Result<()> {
    loop_handle
        .insert_source(cmd_rx, |event, _, state| match event {
            ChannelEvent::Msg(OverlayCmd::SetAssets(assets)) => {
                state.assets = assets;
                if let Some(renderer) = state.renderer.as_mut() {
                    renderer.upload_assets(&state.assets);
                }
                state.mark_all_dirty(true);
            }
            ChannelEvent::Msg(OverlayCmd::UpdateScene {
                scene,
                next_frame_due,
            }) => {
                let layer_changed = state.scene.layer != scene.layer;
                let was_enabled = state.scene.enabled;
                let was_visible = state.scene.has_visible_content();
                state.scene = scene;
                state.next_frame_due = next_frame_due;
                let now_visible = state.scene.has_visible_content();

                if layer_changed {
                    let target = to_sctk_layer(state.scene.layer);
                    for mon in &state.surfaces {
                        mon.layer.set_layer(target);
                        mon.layer.commit();
                    }
                }

                let force = (was_enabled && !state.scene.enabled) || (was_visible && !now_visible);
                state.mark_all_dirty(force);
                state.rearm_timer();
            }
            ChannelEvent::Msg(OverlayCmd::Shutdown) | ChannelEvent::Closed => {
                state.exit = true;
            }
        })
        .map_err(|err| anyhow!("insert command channel: {err:?}"))?;
    Ok(())
}

#[derive(Debug, Clone)]
struct WaylandDisplayRef(NonNull<std::ffi::c_void>);

unsafe impl Send for WaylandDisplayRef {}
unsafe impl Sync for WaylandDisplayRef {}

impl HasDisplayHandle for WaylandDisplayRef {
    fn display_handle(&self) -> std::result::Result<DisplayHandle<'_>, HandleError> {
        let raw = RawDisplayHandle::Wayland(WaylandDisplayHandle::new(self.0));
        // SAFETY: `self.0` points to the live Wayland `wl_display` owned by the
        // overlay thread until all wgpu resources are dropped.
        Ok(unsafe { DisplayHandle::borrow_raw(raw) })
    }
}

struct MonitorSurface {
    // Drop order: wgpu_surface MUST drop before layer / viewport / fractional_scale!
    wgpu_surface: Option<wgpu::Surface<'static>>,
    alpha_mode: wgpu::CompositeAlphaMode,
    fractional_scale: Option<WpFractionalScaleV1>,
    viewport: Option<WpViewport>,
    layer: LayerSurface,
    output: wl_output::WlOutput,
    output_name: String,
    logical_x: i32,
    logical_y: i32,
    logical_w: i32,
    logical_h: i32,
    int_scale: i32,
    frac_scale_120: Option<u32>,
    configured_phys: (u32, u32),
    configured: bool,
    dirty: bool,
    force_draw: bool,
    frame_pending: bool,
    last_frame_request: Option<Instant>,
    last_input_rects: Option<Vec<InputRect>>,
}

impl Drop for MonitorSurface {
    fn drop(&mut self) {
        self.wgpu_surface.take();
        if let Some(fs) = self.fractional_scale.take() {
            fs.destroy();
        }
        if let Some(vp) = self.viewport.take() {
            vp.destroy();
        }
    }
}

impl MonitorSurface {
    fn effective_scale(&self) -> f64 {
        if let Some(n) = self.frac_scale_120 {
            (n as f64 / 120.0).max(0.25)
        } else {
            self.int_scale.max(1) as f64
        }
    }

    fn physical_size(&self) -> (u32, u32) {
        let s = self.effective_scale();
        let w = ((self.logical_w.max(1) as f64) * s).round().max(1.0) as u32;
        let h = ((self.logical_h.max(1) as f64) * s).round().max(1.0) as u32;
        (w, h)
    }
}

struct WaylandState {
    qh: QueueHandle<Self>,
    loop_handle: LoopHandle<'static, Self>,
    registry_state: RegistryState,
    compositor: CompositorState,
    layer_shell: LayerShell,
    output_state: OutputState,
    seat_state: SeatState,
    viewporter: Option<WpViewporter>,
    fractional_scale: Option<WpFractionalScaleManagerV1>,
    pointer: Option<wl_pointer::WlPointer>,

    instance: wgpu::Instance,
    display_ref: WaylandDisplayRef,
    adapter: Option<wgpu::Adapter>,
    target_format: wgpu::TextureFormat,
    renderer: Option<WgpuOverlayRenderer>,
    premultiplied_alpha: bool,

    surfaces: Vec<MonitorSurface>,
    scene: OverlayScene,
    assets: Arc<Vec<Option<OverlayAssetFrames>>>,
    egui_ctx: egui::Context,
    input_tx: Sender<OverlayInputEvent>,
    status: Arc<std::sync::Mutex<OverlayBackendStatus>>,

    timer_token: Option<RegistrationToken>,
    next_frame_due: Option<Instant>,

    hovered_track: Option<usize>,
    pressed: Option<(usize, MouseButton, f32, f32)>,
    last_pointer_global: Option<(f32, f32)>,
    exit: bool,
}

impl WaylandState {
    fn sync_outputs(&mut self) {
        let outputs: Vec<wl_output::WlOutput> = self.output_state.outputs().collect();
        for out in outputs {
            if !self.surfaces.iter().any(|s| s.output == out) {
                self.create_surface_for_output(out);
            }
        }
    }

    fn create_surface_for_output(&mut self, output: wl_output::WlOutput) {
        let info = self.output_state.info(&output);
        let (lx, ly, lw, lh, int_scale, output_name) = extract_output_geometry(info.as_ref());

        let wl_surface = self.compositor.create_surface(&self.qh);
        let layer = self.layer_shell.create_layer_surface(
            &self.qh,
            wl_surface,
            to_sctk_layer(self.scene.layer),
            Some("anima-overlay"),
            Some(&output),
        );
        layer.set_anchor(Anchor::TOP | Anchor::BOTTOM | Anchor::LEFT | Anchor::RIGHT);
        layer.set_exclusive_zone(-1);
        layer.set_keyboard_interactivity(KeyboardInteractivity::None);
        if let Ok(empty) = Region::new(&self.compositor) {
            layer.set_input_region(Some(empty.wl_region()));
        }

        let viewport = self
            .viewporter
            .as_ref()
            .map(|vp| vp.get_viewport(layer.wl_surface(), &self.qh, ()));
        let fractional_scale = if viewport.is_some() {
            self.fractional_scale.as_ref().map(|fs| {
                fs.get_fractional_scale(layer.wl_surface(), &self.qh, layer.wl_surface().clone())
            })
        } else {
            None
        };

        if viewport.is_some() {
            let _ = layer.set_buffer_scale(1);
        } else {
            let _ = layer.set_buffer_scale(int_scale.max(1) as u32);
        }

        layer.commit();

        self.surfaces.push(MonitorSurface {
            wgpu_surface: None,
            alpha_mode: wgpu::CompositeAlphaMode::PreMultiplied,
            fractional_scale,
            viewport,
            layer,
            output,
            output_name,
            logical_x: lx,
            logical_y: ly,
            logical_w: lw,
            logical_h: lh,
            int_scale,
            frac_scale_120: None,
            configured_phys: (0, 0),
            configured: false,
            dirty: false,
            force_draw: false,
            frame_pending: false,
            last_frame_request: None,
            last_input_rects: Some(Vec::new()),
        });
        self.update_status();
    }

    fn update_status(&self) {
        if let Ok(mut st) = self.status.lock() {
            st.surface_count = self.surfaces.iter().filter(|s| s.configured).count();
            st.active_outputs = self
                .surfaces
                .iter()
                .map(|s| {
                    format!(
                        "{} ({}x{} @{:.2}x)",
                        s.output_name,
                        s.logical_w,
                        s.logical_h,
                        s.effective_scale()
                    )
                })
                .collect();
        }
    }

    fn mark_all_dirty(&mut self, force: bool) {
        for mon in &mut self.surfaces {
            if mon.configured {
                mon.dirty = true;
                if force {
                    mon.force_draw = true;
                }
            }
        }
    }

    fn rearm_timer(&mut self) {
        if let Some(tok) = self.timer_token.take() {
            self.loop_handle.remove(tok);
        }
        let Some(deadline) = self.next_frame_due else {
            return;
        };
        let timer = Timer::from_deadline(deadline);
        match self.loop_handle.insert_source(timer, |_, _, state| {
            state.next_frame_due = None;
            state.timer_token = None;
            state.mark_all_dirty(false);
            state.egui_ctx.request_repaint();
            TimeoutAction::Drop
        }) {
            Ok(tok) => self.timer_token = Some(tok),
            Err(err) => log::warn!("failed to arm overlay timer: {err:?}"),
        }
    }

    fn ensure_surface_ready(&mut self, idx: usize) {
        let mon = &self.surfaces[idx];
        let (pw, ph) = mon.physical_size();
        let needs_create = mon.wgpu_surface.is_none();
        let needs_resize = mon.configured_phys != (pw, ph);

        if needs_create {
            let Some(win_ptr) = NonNull::new(mon.layer.wl_surface().id().as_ptr().cast()) else {
                return;
            };
            let raw_display_handle =
                RawDisplayHandle::Wayland(WaylandDisplayHandle::new(self.display_ref.0));
            let raw_window_handle = RawWindowHandle::Wayland(WaylandWindowHandle::new(win_ptr));
            let surface = unsafe {
                self.instance
                    .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                        raw_display_handle: Some(raw_display_handle),
                        raw_window_handle,
                    })
            };
            let surface = match surface {
                Ok(s) => s,
                Err(err) => {
                    log::error!("failed to create wgpu surface on Wayland layer: {err}");
                    if let Ok(mut st) = self.status.lock() {
                        st.last_error = Some(format!("create_surface: {err}"));
                    }
                    return;
                }
            };

            if self.adapter.is_none() {
                let adapter = match pollster::block_on(self.instance.request_adapter(
                    &wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::LowPower,
                        compatible_surface: Some(&surface),
                        force_fallback_adapter: false,
                        apply_limit_buckets: false,
                    },
                )) {
                    Ok(a) => a,
                    Err(err) => {
                        log::error!("no wgpu adapter for Wayland layer: {err}");
                        if let Ok(mut st) = self.status.lock() {
                            st.last_error = Some(format!("request_adapter: {err}"));
                        }
                        return;
                    }
                };
                let (device, queue) = match pollster::block_on(
                    adapter.request_device(&wgpu::DeviceDescriptor::default()),
                ) {
                    Ok(dq) => dq,
                    Err(err) => {
                        log::error!("request_device failed for Wayland layer: {err}");
                        return;
                    }
                };
                let caps = surface.get_capabilities(&adapter);
                let format = egui_wgpu::preferred_framebuffer_format(&caps.formats)
                    .unwrap_or(wgpu::TextureFormat::Bgra8Unorm);
                let alpha_mode = pick_alpha_mode(&caps.alpha_modes);
                self.premultiplied_alpha = alpha_mode != wgpu::CompositeAlphaMode::PostMultiplied;
                self.target_format = format;
                let mut renderer = WgpuOverlayRenderer::new(device, queue, format);
                renderer.upload_assets(&self.assets);
                self.renderer = Some(renderer);
                self.adapter = Some(adapter);
            }

            if let Some(adapter) = self.adapter.as_ref() {
                let caps = surface.get_capabilities(adapter);
                self.surfaces[idx].alpha_mode = pick_alpha_mode(&caps.alpha_modes);
            }
            self.surfaces[idx].wgpu_surface = Some(surface);
        }

        if needs_create || needs_resize {
            if let (Some(renderer), Some(adapter)) = (self.renderer.as_ref(), self.adapter.as_ref())
            {
                let mon = &mut self.surfaces[idx];
                if let Some(surface) = mon.wgpu_surface.as_ref() {
                    if let Some(vp) = &mon.viewport {
                        vp.set_destination(mon.logical_w.max(1), mon.logical_h.max(1));
                        let _ = mon.layer.set_buffer_scale(1);
                    } else {
                        let _ = mon.layer.set_buffer_scale(mon.int_scale.max(1) as u32);
                    }

                    if let Some(mut cfg) = surface.get_default_config(adapter, pw, ph) {
                        cfg.format = self.target_format;
                        cfg.alpha_mode = mon.alpha_mode;
                        cfg.present_mode = wgpu::PresentMode::Fifo;
                        cfg.desired_maximum_frame_latency = 1;
                        surface.configure(renderer.device(), &cfg);
                        mon.configured_phys = (pw, ph);
                    }
                }
            }
        }
    }

    fn update_input_region(&mut self, idx: usize) {
        let mon = &mut self.surfaces[idx];
        let rects = build_input_rects_for_surface(
            &self.scene,
            &self.assets,
            (mon.logical_x as f32, mon.logical_y as f32),
            (mon.logical_w, mon.logical_h),
        );
        if mon.last_input_rects.as_ref() == Some(&rects) {
            return;
        }
        if let Ok(region) = Region::new(&self.compositor) {
            for r in &rects {
                region.add(r.x, r.y, r.w, r.h);
            }
            mon.layer.set_input_region(Some(region.wl_region()));
            mon.last_input_rects = Some(rects);
        }
    }

    fn flush_dirty_surfaces(&mut self) {
        let now = Instant::now();
        let mut any_rendered = false;
        let mut next_anim_in: Option<Duration> = None;

        for track in &mut self.scene.tracks {
            if let Some(asset) = track
                .asset_index
                .and_then(|ai| self.assets.get(ai))
                .and_then(|a| a.as_ref())
            {
                let (fi, next_in) = track.resolve_frame(asset, now);
                track.frame_index = fi;
                if self.scene.enabled && track.visible && !track.paused {
                    if let Some(d) = next_in {
                        next_anim_in = Some(next_anim_in.map_or(d, |cur| cur.min(d)));
                    }
                }
            }
        }

        for idx in 0..self.surfaces.len() {
            if !self.surfaces[idx].configured || !self.surfaces[idx].dirty {
                continue;
            }
            // If compositor has withheld wl_surface::frame callbacks (e.g. occluded),
            // avoid busy rendering: only allow forced clears or >= 1 FPS fallback if enabled.
            if self.surfaces[idx].frame_pending && !self.surfaces[idx].force_draw {
                let occluded_elapsed = self.surfaces[idx]
                    .last_frame_request
                    .is_some_and(|t| now.saturating_duration_since(t) >= Duration::from_secs(1));
                if self.scene.power_save || !occluded_elapsed {
                    continue;
                }
            }

            self.ensure_surface_ready(idx);
            self.update_input_region(idx);

            let (origin, size, premul) = {
                let mon = &self.surfaces[idx];
                (
                    (mon.logical_x as f32, mon.logical_y as f32),
                    (mon.logical_w as f32, mon.logical_h as f32),
                    mon.alpha_mode != wgpu::CompositeAlphaMode::PostMultiplied,
                )
            };

            let Some(surface) = self.surfaces[idx].wgpu_surface.as_ref() else {
                continue;
            };
            let tex = match surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(frame)
                | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
                wgpu::CurrentSurfaceTexture::Outdated => {
                    self.surfaces[idx].configured_phys = (0, 0);
                    continue;
                }
                wgpu::CurrentSurfaceTexture::Lost => {
                    self.surfaces[idx].wgpu_surface = None;
                    self.surfaces[idx].configured_phys = (0, 0);
                    continue;
                }
                wgpu::CurrentSurfaceTexture::Timeout
                | wgpu::CurrentSurfaceTexture::Occluded
                | wgpu::CurrentSurfaceTexture::Validation => {
                    continue;
                }
            };

            let view = tex
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            if let Some(renderer) = self.renderer.as_mut() {
                renderer.render_surface(&view, origin, size, premul, &self.scene);
                let wl_surf = self.surfaces[idx].layer.wl_surface();
                wl_surf.frame(&self.qh, wl_surf.clone());
                self.surfaces[idx].frame_pending = true;
                self.surfaces[idx].last_frame_request = Some(now);
                self.surfaces[idx].dirty = false;
                self.surfaces[idx].force_draw = false;
                renderer.queue().present(tex);
                any_rendered = true;
            }
        }

        if any_rendered {
            if let Some(d) = next_anim_in {
                let due = now + d;
                if self.next_frame_due.is_none_or(|cur| due < cur) {
                    self.next_frame_due = Some(due);
                    self.rearm_timer();
                }
            }
        }
    }

    fn handle_pointer_event(&mut self, event: &PointerEvent) {
        let Some(mon) = self
            .surfaces
            .iter()
            .find(|s| s.layer.wl_surface() == &event.surface)
        else {
            return;
        };
        let gx = mon.logical_x as f32 + event.position.0 as f32;
        let gy = mon.logical_y as f32 + event.position.1 as f32;

        match event.kind {
            PointerEventKind::Enter { .. } | PointerEventKind::Motion { .. } => {
                let hit = hit_test_scene(&self.scene, &self.assets, gx, gy);
                if hit != self.hovered_track {
                    if let Some(prev) = self.hovered_track.take() {
                        let _ = self
                            .input_tx
                            .send(OverlayInputEvent::HoverLeave { track: prev });
                    }
                    if let Some(next) = hit {
                        self.hovered_track = Some(next);
                        let _ = self.input_tx.send(OverlayInputEvent::HoverEnter {
                            track: next,
                            x: gx,
                            y: gy,
                        });
                    }
                    self.egui_ctx.request_repaint();
                }
                if let (Some((tr, MouseButton::Left, _, _)), Some((px, py))) =
                    (self.pressed, self.last_pointer_global)
                {
                    let dx = gx - px;
                    let dy = gy - py;
                    if dx.abs() > 0.01 || dy.abs() > 0.01 {
                        let _ =
                            self.input_tx
                                .send(OverlayInputEvent::DragMove { track: tr, dx, dy });
                        self.egui_ctx.request_repaint();
                    }
                }
                self.last_pointer_global = Some((gx, gy));
            }
            PointerEventKind::Leave { .. } => {
                if let Some(prev) = self.hovered_track.take() {
                    let _ = self
                        .input_tx
                        .send(OverlayInputEvent::HoverLeave { track: prev });
                    self.egui_ctx.request_repaint();
                }
                self.last_pointer_global = None;
            }
            PointerEventKind::Press { button, .. } => {
                let Some(btn) = map_wl_button(button) else {
                    return;
                };
                if let Some(tr) = hit_test_scene(&self.scene, &self.assets, gx, gy) {
                    self.pressed = Some((tr, btn, gx, gy));
                    self.last_pointer_global = Some((gx, gy));
                    let _ = self.input_tx.send(OverlayInputEvent::PointerDown {
                        track: tr,
                        button: btn,
                        x: gx,
                        y: gy,
                    });
                    self.egui_ctx.request_repaint();
                }
            }
            PointerEventKind::Release { button, .. } => {
                let Some(btn) = map_wl_button(button) else {
                    return;
                };
                if let Some((tr, pbtn, _, _)) = self.pressed {
                    if pbtn == btn {
                        self.pressed = None;
                        let _ = self.input_tx.send(OverlayInputEvent::PointerUp {
                            track: tr,
                            button: btn,
                            x: gx,
                            y: gy,
                        });
                        self.egui_ctx.request_repaint();
                    }
                }
            }
            PointerEventKind::Axis { .. } => {}
        }
    }
}

fn to_sctk_layer(layer: OverlayLayer) -> Layer {
    match layer {
        OverlayLayer::Overlay => Layer::Overlay,
        OverlayLayer::Top => Layer::Top,
    }
}

fn map_wl_button(btn: u32) -> Option<MouseButton> {
    match btn {
        BTN_LEFT => Some(MouseButton::Left),
        BTN_RIGHT => Some(MouseButton::Right),
        BTN_MIDDLE => Some(MouseButton::Middle),
        _ => None,
    }
}

fn pick_alpha_mode(modes: &[wgpu::CompositeAlphaMode]) -> wgpu::CompositeAlphaMode {
    if modes.contains(&wgpu::CompositeAlphaMode::PreMultiplied) {
        wgpu::CompositeAlphaMode::PreMultiplied
    } else if modes.contains(&wgpu::CompositeAlphaMode::PostMultiplied) {
        wgpu::CompositeAlphaMode::PostMultiplied
    } else {
        wgpu::CompositeAlphaMode::Auto
    }
}

fn extract_output_geometry(info: Option<&OutputInfo>) -> (i32, i32, i32, i32, i32, String) {
    let Some(info) = info else {
        return (0, 0, 1920, 1080, 1, "output".to_string());
    };
    let scale = info.scale_factor.max(1);
    let (lx, ly) = info.logical_position.unwrap_or(info.location);
    let (lw, lh) = info.logical_size.unwrap_or_else(|| {
        let mode = info
            .modes
            .iter()
            .find(|m| m.current)
            .or_else(|| info.modes.first());
        match mode {
            Some(m) => (
                (m.dimensions.0 / scale).max(1),
                (m.dimensions.1 / scale).max(1),
            ),
            None => (1920, 1080),
        }
    });
    let name = info
        .name
        .clone()
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| format!("wl_output-{}", info.id));
    (lx, ly, lw.max(1), lh.max(1), scale, name)
}

impl CompositorHandler for WaylandState {
    fn scale_factor_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        surface: &wl_surface::WlSurface,
        new_factor: i32,
    ) {
        if let Some(mon) = self
            .surfaces
            .iter_mut()
            .find(|s| s.layer.wl_surface() == surface)
        {
            mon.int_scale = new_factor.max(1);
            if mon.configured {
                mon.dirty = true;
            }
        }
        self.update_status();
    }

    fn transform_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _new_transform: wl_output::Transform,
    ) {
    }

    fn frame(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        surface: &wl_surface::WlSurface,
        _time: u32,
    ) {
        if let Some(mon) = self
            .surfaces
            .iter_mut()
            .find(|s| s.layer.wl_surface() == surface)
        {
            mon.frame_pending = false;
        }
    }

    fn surface_enter(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _output: &wl_output::WlOutput,
    ) {
    }

    fn surface_leave(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _output: &wl_output::WlOutput,
    ) {
    }
}

impl OutputHandler for WaylandState {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.output_state
    }

    fn new_output(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        output: wl_output::WlOutput,
    ) {
        if !self.surfaces.iter().any(|s| s.output == output) {
            self.create_surface_for_output(output);
        }
    }

    fn update_output(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        output: wl_output::WlOutput,
    ) {
        let info = self.output_state.info(&output);
        let (lx, ly, lw, lh, int_scale, output_name) = extract_output_geometry(info.as_ref());
        if let Some(mon) = self.surfaces.iter_mut().find(|s| s.output == output) {
            mon.logical_x = lx;
            mon.logical_y = ly;
            mon.logical_w = lw;
            mon.logical_h = lh;
            mon.int_scale = int_scale;
            mon.output_name = output_name;
            if mon.configured {
                mon.dirty = true;
            }
        }
        self.update_status();
    }

    fn output_destroyed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        output: wl_output::WlOutput,
    ) {
        self.surfaces.retain(|s| s.output != output);
        self.update_status();
    }
}

impl LayerShellHandler for WaylandState {
    fn closed(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, layer: &LayerSurface) {
        self.surfaces.retain(|s| s.layer != *layer);
        self.update_status();
    }

    fn configure(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        layer: &LayerSurface,
        configure: LayerSurfaceConfigure,
        _serial: u32,
    ) {
        if let Some(mon) = self.surfaces.iter_mut().find(|s| s.layer == *layer) {
            if configure.new_size.0 > 0 {
                mon.logical_w = configure.new_size.0 as i32;
            }
            if configure.new_size.1 > 0 {
                mon.logical_h = configure.new_size.1 as i32;
            }
            mon.configured = true;
            mon.frame_pending = false;
            mon.dirty = true;
            mon.force_draw = true;
        }
        self.update_status();
    }
}

impl SeatHandler for WaylandState {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.seat_state
    }

    fn new_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}

    fn new_capability(
        &mut self,
        _conn: &Connection,
        qh: &QueueHandle<Self>,
        seat: wl_seat::WlSeat,
        capability: Capability,
    ) {
        if capability == Capability::Pointer && self.pointer.is_none() {
            if let Ok(ptr) = self.seat_state.get_pointer(qh, &seat) {
                self.pointer = Some(ptr);
            }
        }
    }

    fn remove_capability(
        &mut self,
        _conn: &Connection,
        _: &QueueHandle<Self>,
        _: wl_seat::WlSeat,
        capability: Capability,
    ) {
        if capability == Capability::Pointer {
            if let Some(ptr) = self.pointer.take() {
                ptr.release();
            }
        }
    }

    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}
}

impl PointerHandler for WaylandState {
    fn pointer_frame(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _pointer: &wl_pointer::WlPointer,
        events: &[PointerEvent],
    ) {
        for event in events {
            self.handle_pointer_event(event);
        }
    }
}

impl Dispatch<WpViewporter, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &WpViewporter,
        _: wp_viewporter::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpViewport, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &WpViewport,
        _: wp_viewport::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpFractionalScaleManagerV1, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &WpFractionalScaleManagerV1,
        _: wp_fractional_scale_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpFractionalScaleV1, wl_surface::WlSurface> for WaylandState {
    fn event(
        state: &mut Self,
        _: &WpFractionalScaleV1,
        event: wp_fractional_scale_v1::Event,
        surface: &wl_surface::WlSurface,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wp_fractional_scale_v1::Event::PreferredScale { scale } = event {
            if let Some(mon) = state
                .surfaces
                .iter_mut()
                .find(|s| s.layer.wl_surface() == surface)
            {
                let next = Some(scale.max(30));
                if mon.frac_scale_120 != next {
                    mon.frac_scale_120 = next;
                    if mon.configured {
                        mon.dirty = true;
                    }
                    state.update_status();
                }
            }
        }
    }
}

delegate_compositor!(WaylandState);
delegate_output!(WaylandState);
delegate_seat!(WaylandState);
delegate_pointer!(WaylandState);
delegate_layer!(WaylandState);
delegate_registry!(WaylandState);

impl ProvidesRegistryState for WaylandState {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry_state
    }
    registry_handlers![OutputState, SeatState];
}
