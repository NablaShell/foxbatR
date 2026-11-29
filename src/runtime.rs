//! Trigger state machine and animation-track evaluation.
//!
//! This is a line-by-line port of `mdaa_runner.MDaaRunner` (the runtime shipped
//! with AnimaTriggers/AnimaEngine), split into pure data + `tick()` so it can be
//! unit-tested without a screen or a GUI.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;

use crate::matcher::{self, RefFeatures};
use crate::mdaa::{Action, ChromaKeyCfg, InteractionKind, MatchCfg, RawAsset, RawPack, RefMode};
use crate::platform::{MouseButton, OverlayInputEvent};

#[derive(Debug, Clone)]
pub enum SoundSource {
    File(PathBuf),
    /// Audio embedded inside the `.mdaa` archive.
    Bytes(Arc<Vec<u8>>, String),
}

#[derive(Debug, Clone)]
pub struct SoundEvent {
    pub source: SoundSource,
    pub volume: f32,
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct RegionRuntime {
    pub id: String,
    pub name: String,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub anchor: Option<RefFeatures>,
    pub seq: Vec<RefFeatures>,
    pub clip_frames: usize,
    pub anchor_index: usize,
}

#[derive(Debug, Clone)]
pub struct ResolvedTrigger {
    pub event: InteractionKind,
    pub sound: Option<SoundSource>,
    pub volume: f32,
    pub label: String,
    pub target_track: Option<usize>,
    pub duration_ms: Option<i64>,
    pub next_state: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TrackRuntime {
    pub id: String,
    pub name: String,
    pub start_visible: bool,
    pub actions: Vec<Action>,
    /// Indices into `actions`, sorted by `t_ms` (stable).
    pub by_time: Vec<usize>,
    pub asset_w: f32,
    pub asset_h: f32,
    pub asset_source: String,
    pub frame_count: usize,
    pub sounds: HashMap<usize, SoundSource>,
    pub interactive: bool,
    pub draggable: bool,
    pub triggers: Vec<ResolvedTrigger>,
    pub chroma_key: Option<ChromaKeyCfg>,
}

#[derive(Debug, Clone)]
pub struct PackRuntime {
    pub id: String,
    pub name: String,
    pub path: PathBuf,
    pub cfg: MatchCfg,
    pub regions: Vec<RegionRuntime>,
    pub tracks: Vec<TrackRuntime>,
    pub fps: f64,
    pub start_index: usize,
    pub end_index: Option<usize>,
    pub frame_count: usize,
    pub speed_mult: f32,
    pub anim_speed: f32,
    pub warnings: Vec<String>,
}

impl PackRuntime {
    pub fn seq_total(&self) -> usize {
        self.regions.iter().map(|r| r.seq.len()).max().unwrap_or(0)
    }

    pub fn has_usable_regions(&self) -> bool {
        self.regions
            .iter()
            .any(|r| r.anchor.is_some() || !r.seq.is_empty())
    }

    pub fn has_interactive_tracks(&self) -> bool {
        self.tracks
            .iter()
            .any(|t| t.interactive || t.draggable || !t.triggers.is_empty())
    }
}

/// Optional runtime overrides coming from the UI; `None` means "use pack value".
#[derive(Debug, Clone, Default)]
pub struct RunOpts {
    pub threshold: Option<f32>,
    pub speed_mult: Option<f32>,
    pub anim_speed: Option<f32>,
    /// Upgrade the reference aHash matcher to aHash+NCC.
    pub enhance_matcher: bool,
    /// Allow pointer interaction on visible tracks even if pack leaves `interactive` unset.
    pub interactive_overlay: bool,
}

impl RunOpts {
    pub fn threshold(&self, pack: &PackRuntime) -> f32 {
        self.threshold.unwrap_or(pack.cfg.threshold)
    }
    pub fn speed(&self, pack: &PackRuntime) -> f32 {
        self.speed_mult.unwrap_or(pack.speed_mult).clamp(0.05, 10.0)
    }
    pub fn anim_speed(&self, pack: &PackRuntime) -> f32 {
        self.anim_speed.unwrap_or(pack.anim_speed).clamp(0.05, 10.0)
    }
}

/// Build the immutable runtime data from a loaded pack.
///
/// Returns the decoded assets as well, so the GUI can turn them into textures
/// while the runtime keeps the metadata it needs (frame counts, sizes).
pub fn build_runtime(raw: RawPack) -> (PackRuntime, Vec<Option<RawAsset>>) {
    let cfg = MatchCfg::from_pack(&raw.pack, &raw.meta);
    let RawPack {
        path,
        pack,
        meta,
        clips,
        assets,
        embedded_sounds,
        mut warnings,
    } = raw;

    let frame_count = clips
        .iter()
        .filter_map(|c| c.as_ref().map(|c| c.frames.len()))
        .max()
        .unwrap_or(0);

    let start_index = pack.event.start_index.max(0) as usize;
    let end_index = pack.event.end_index.map(|v| v.max(0) as usize);
    let pack_dir = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();

    let mut regions = Vec::with_capacity(pack.regions.len());
    for (i, r) in pack.regions.iter().enumerate() {
        let clip_frames: Vec<&crate::mdaa::RgbFrame> = clips
            .get(i)
            .and_then(|c| c.as_ref())
            .map(|c| {
                let total = c.frames.len();
                if total == 0 {
                    return Vec::new();
                }
                let s = start_index.min(total - 1);
                let e = end_index.unwrap_or(total - 1).min(total - 1).max(s);
                c.frames[s..=e].iter().collect()
            })
            .unwrap_or_default();

        let mut anchor = None;
        let mut seq = Vec::new();
        let mut anchor_index = 0;
        if !clip_frames.is_empty() {
            anchor_index = cfg.ref_frame_index.min(clip_frames.len() - 1);
            if cfg.ref_mode == RefMode::Sequencer {
                for k in 0..cfg.seq_len {
                    let idx = anchor_index + k * cfg.seq_step;
                    if idx >= clip_frames.len() {
                        break;
                    }
                    let f = clip_frames[idx];
                    seq.push(matcher::features(&f.data, f.w, f.h));
                }
            } else {
                let f = clip_frames[anchor_index];
                anchor = Some(matcher::features(&f.data, f.w, f.h));
            }
        }
        if anchor.is_none() && seq.is_empty() {
            warnings.push(format!(
                "region '{}': reference frame unavailable (matcher will skip it)",
                if r.name.is_empty() {
                    r.id.as_str()
                } else {
                    r.name.as_str()
                }
            ));
        }

        regions.push(RegionRuntime {
            id: r.id.clone(),
            name: r.name.clone(),
            x: r.x,
            y: r.y,
            w: r.w,
            h: r.h,
            anchor,
            seq,
            clip_frames: clip_frames.len(),
            anchor_index,
        });
    }

    let track_ids_names: Vec<(String, String)> = pack
        .animations
        .iter()
        .map(|tr| (tr.id.clone(), tr.name.clone()))
        .collect();

    let mut tracks = Vec::with_capacity(pack.animations.len());
    for (i, tr) in pack.animations.iter().enumerate() {
        let asset = assets.get(i).and_then(|a| a.as_ref());
        let (asset_w, asset_h, frame_count, asset_source) = asset
            .and_then(|a| {
                a.frames
                    .first()
                    .map(|f| (f.w, f.h, a.frames.len(), a.source.clone()))
            })
            .map(|(w, h, n, s)| (w as f32, h as f32, n, s))
            .unwrap_or((0.0, 0.0, 0, tr.asset_path.clone()));

        let mut sounds = HashMap::new();
        for (ai, action) in tr.actions.iter().enumerate() {
            if action.kind != "sound" {
                continue;
            }
            let Some(raw_path) = action
                .path
                .clone()
                .or_else(|| action.sound_path.clone())
                .filter(|p| !p.trim().is_empty())
            else {
                continue;
            };
            if let Some(src) = resolve_sound_source(&raw_path, &embedded_sounds, &pack_dir) {
                sounds.insert(ai, src);
            } else {
                warnings.push(format!(
                    "track '{}': sound not found: {raw_path}",
                    if tr.name.is_empty() {
                        tr.id.as_str()
                    } else {
                        tr.name.as_str()
                    }
                ));
            }
        }

        let mut triggers = Vec::new();
        for trig in &tr.triggers {
            let Some(event) = trig.event else {
                continue;
            };
            let sound = trig
                .sound_path
                .as_deref()
                .filter(|p| !p.trim().is_empty())
                .and_then(|p| resolve_sound_source(p, &embedded_sounds, &pack_dir));
            let target_track = trig.target_track.as_deref().and_then(|target| {
                track_ids_names
                    .iter()
                    .position(|(id, name)| id == target || name == target)
            });
            let track_label = if tr.name.is_empty() { &tr.id } else { &tr.name };
            triggers.push(ResolvedTrigger {
                event,
                sound,
                volume: trig.volume.clamp(0.0, 1.0) as f32,
                label: format!("{track_label} ({event:?})"),
                target_track,
                duration_ms: trig.duration_ms,
                next_state: trig.next_state.clone(),
            });
        }

        let mut by_time: Vec<usize> = (0..tr.actions.len()).collect();
        by_time.sort_by_key(|&i| tr.actions[i].t_ms);

        tracks.push(TrackRuntime {
            id: tr.id.clone(),
            name: if tr.name.is_empty() {
                tr.id.clone()
            } else {
                tr.name.clone()
            },
            start_visible: tr.start_visible,
            actions: tr.actions.clone(),
            by_time,
            asset_w,
            asset_h,
            asset_source,
            frame_count,
            sounds,
            interactive: tr.interactive,
            draggable: tr.draggable,
            triggers,
            chroma_key: tr.chroma_key,
        });
    }

    let speed_mult = meta.speed_mult.unwrap_or(1.0).clamp(0.05, 10.0) as f32;
    let anim_speed = meta.anim_speed_mult.unwrap_or(1.0).clamp(0.05, 10.0) as f32;

    let rt = PackRuntime {
        id: pack.id,
        name: pack.name,
        path,
        cfg,
        regions,
        tracks,
        fps: if pack.event.fps > 0.0 {
            pack.event.fps
        } else {
            30.0
        },
        start_index,
        end_index,
        frame_count,
        speed_mult,
        anim_speed,
        warnings,
    };
    (rt, assets)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrackInteractionPhase {
    #[default]
    Idle,
    Hover,
    Click,
    Dragging,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TrackLive {
    pub cx: f32,
    pub cy: f32,
    pub visible: bool,
    pub t_local: i64,
    pub loop_count: i64,
    pub drag_dx: f32,
    pub drag_dy: f32,
    pub hovered: bool,
    pub pressed: bool,
    pub phase: TrackInteractionPhase,
    pub override_visible_until_ms: Option<i64>,
    pub phase_reset_at_ms: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct LiveState {
    pub running: bool,
    pub active: bool,
    pub trigger_ok_count: u32,
    pub active_start_ms: i64,
    pub last_detect_ms: i64,
    pub cooldown_anchor_ms: i64,

    pub seq_step_i: usize,
    pub seq_ok_streak: u32,
    pub seq_block_until_ms: i64,

    /// Per-region scores from the last capture; `None` = disabled/unavailable.
    pub scores: Vec<Option<f32>>,
    pub best: f32,
    pub passed: bool,
    pub compare_step: usize,

    pub tracks: Vec<TrackLive>,
    pub prev_t: Vec<i64>,
    pub prev_loop: Vec<i64>,
    pub fired_sound_keys: HashSet<String>,

    pub enabled: Vec<bool>,
    pub simulate_until_ms: i64,

    pub ticks: u64,
    pub fired_count: u64,
    pub activated_at_ms: i64,
    pub last_error: Option<String>,
    pub events: VecDeque<String>,
}

impl LiveState {
    pub fn new(pack: &PackRuntime) -> Self {
        Self {
            running: false,
            active: false,
            trigger_ok_count: 0,
            active_start_ms: 0,
            last_detect_ms: 0,
            cooldown_anchor_ms: -1_000_000_000,
            seq_step_i: 0,
            seq_ok_streak: 0,
            seq_block_until_ms: 0,
            scores: vec![None; pack.regions.len()],
            best: 0.0,
            passed: false,
            compare_step: 0,
            tracks: vec![TrackLive::default(); pack.tracks.len()],
            prev_t: vec![0; pack.tracks.len()],
            prev_loop: vec![0; pack.tracks.len()],
            fired_sound_keys: HashSet::new(),
            enabled: vec![true; pack.regions.len()],
            simulate_until_ms: 0,
            ticks: 0,
            fired_count: 0,
            activated_at_ms: 0,
            last_error: None,
            events: VecDeque::new(),
        }
    }

    pub fn log(&mut self, now_ms: i64, msg: impl Into<String>) {
        let secs = now_ms as f64 / 1000.0;
        self.events
            .push_back(format!("[{secs:10.3}] {}", msg.into()));
        while self.events.len() > 300 {
            self.events.pop_front();
        }
    }

    pub fn begin(&mut self, pack: &PackRuntime, now_ms: i64) {
        self.running = true;
        self.active = false;
        self.trigger_ok_count = 0;
        self.active_start_ms = 0;
        self.last_detect_ms = 0;
        self.cooldown_anchor_ms = -1_000_000_000;
        self.seq_step_i = 0;
        self.seq_ok_streak = 0;
        self.seq_block_until_ms = 0;
        self.scores = vec![None; pack.regions.len()];
        self.best = 0.0;
        self.passed = false;
        self.compare_step = 0;
        self.prev_t = vec![0; pack.tracks.len()];
        self.prev_loop = vec![0; pack.tracks.len()];
        self.fired_sound_keys.clear();
        self.tracks = vec![TrackLive::default(); pack.tracks.len()];
        self.last_error = None;
        self.activated_at_ms = 0;
        self.log(now_ms, format!("started '{}'", pack.name));
    }

    pub fn stop(&mut self, pack: &PackRuntime, now_ms: i64) {
        self.running = false;
        self.active = false;
        self.trigger_ok_count = 0;
        for t in &mut self.tracks {
            t.visible = false;
        }
        self.fired_sound_keys.clear();
        self.prev_t = vec![0; pack.tracks.len()];
        self.prev_loop = vec![0; pack.tracks.len()];
        self.log(now_ms, "stopped");
    }

    /// Which reference step the capture worker should compare against.
    pub fn compare_step(&self, pack: &PackRuntime, now_ms: i64) -> (usize, bool) {
        let total = pack.seq_total();
        if total == 0 {
            return (0, true);
        }
        let blocked = now_ms < self.seq_block_until_ms;
        let step = if self.seq_step_i >= total {
            0
        } else {
            self.seq_step_i
        };
        (if blocked { 0 } else { step }, blocked)
    }

    pub fn tick(
        &mut self,
        now_ms: i64,
        pack: &PackRuntime,
        opts: &RunOpts,
        scores: &[Option<f32>],
        simulated: bool,
        sounds: &mut Vec<SoundEvent>,
    ) {
        self.ticks += 1;
        self.scores = scores.to_vec();
        let th = opts.threshold(pack);
        let cfg = &pack.cfg;

        let interactive_companion = !pack.has_usable_regions()
            && (pack.has_interactive_tracks() || opts.interactive_overlay);

        let best = scores
            .iter()
            .enumerate()
            .filter(|(i, _)| self.enabled.get(*i).copied().unwrap_or(true))
            .filter_map(|(_, s)| *s)
            .fold(0.0f32, f32::max);
        self.best = if simulated { 1.0 } else { best };
        self.passed = simulated || interactive_companion || self.best >= th;

        let in_cooldown = (now_ms - self.cooldown_anchor_ms) < cfg.cooldown_ms;

        let detected_any = self.passed;
        let detected_for_keepalive = detected_any;

        if detected_for_keepalive {
            self.last_detect_ms = now_ms;
            if !self.active {
                if interactive_companion || !in_cooldown {
                    self.trigger_ok_count = if interactive_companion {
                        cfg.start_frames
                    } else {
                        self.trigger_ok_count + 1
                    };
                    if self.trigger_ok_count >= cfg.start_frames {
                        self.active = true;
                        self.active_start_ms = now_ms;
                        self.activated_at_ms = now_ms;
                        self.fired_count += 1;
                        if cfg.cooldown_from == crate::mdaa::CooldownFrom::Activate {
                            self.cooldown_anchor_ms = now_ms;
                        }
                        self.fired_sound_keys.clear();
                        self.prev_t = vec![0; pack.tracks.len()];
                        self.prev_loop = vec![0; pack.tracks.len()];
                        self.log(
                            now_ms,
                            if interactive_companion {
                                "INTERACTIVE companion active".to_string()
                            } else {
                                format!("TRIGGERED  best={:.3}  threshold={:.3}", self.best, th)
                            },
                        );
                        for (i, tr) in pack.tracks.iter().enumerate() {
                            self.tracks[i].visible = track_visibility(tr, 0);
                        }
                    }
                } else {
                    self.trigger_ok_count = 0;
                }
            } else {
                self.trigger_ok_count = cfg.start_frames;
            }
        } else {
            self.trigger_ok_count = 0;
            if self.active && cfg.stop_on_mismatch {
                if now_ms - self.last_detect_ms > cfg.stop_grace_ms {
                    self.active = false;
                    if cfg.cooldown_from == crate::mdaa::CooldownFrom::Deactivate {
                        self.cooldown_anchor_ms = now_ms;
                    }
                    for t in &mut self.tracks {
                        t.visible = false;
                    }
                    self.fired_sound_keys.clear();
                    self.log(now_ms, format!("released  best={:.3}", self.best));
                }
            }
        }

        // Sequencer progression (mirrors `_compute_scores` in the reference).
        if cfg.ref_mode == RefMode::Sequencer {
            let total = pack.seq_total();
            let blocked = now_ms < self.seq_block_until_ms;
            self.compare_step = if blocked {
                0
            } else if self.seq_step_i >= total {
                0
            } else {
                self.seq_step_i
            };
            if total > 0 {
                if blocked {
                    self.seq_ok_streak = 0;
                    self.seq_step_i = 0;
                } else if self.passed {
                    self.seq_ok_streak += 1;
                    if self.seq_ok_streak >= cfg.start_frames {
                        self.seq_ok_streak = 0;
                        self.seq_step_i += 1;
                        if self.seq_step_i >= total {
                            self.seq_step_i = 0;
                            self.log(now_ms, "sequence completed");
                            if cfg.loop_delay_ms > 0 {
                                self.seq_block_until_ms = now_ms + cfg.loop_delay_ms;
                            }
                        }
                    }
                } else {
                    self.seq_ok_streak = 0;
                    self.seq_step_i = 0;
                }
            }
        }

        if !self.active {
            return;
        }

        let elapsed =
            ((now_ms - self.active_start_ms) as f64 * opts.speed(pack) as f64).round() as i64;

        for (ti, tr) in pack.tracks.iter().enumerate() {
            let loop_len = track_loop_length_ms(tr);
            let (t_local, loop_count) = if loop_len <= 0 {
                (elapsed, 0)
            } else {
                (elapsed.rem_euclid(loop_len), elapsed.div_euclid(loop_len))
            };

            let loop_changed = loop_count != self.prev_loop[ti];
            if loop_changed {
                let prefix = format!("{}|", tr.id);
                self.fired_sound_keys.retain(|k| !k.starts_with(&prefix));
                self.prev_t[ti] = 0;
            }

            let prev_t = self.prev_t[ti];
            self.prev_t[ti] = t_local;
            self.prev_loop[ti] = loop_count;

            let live = &mut self.tracks[ti];
            live.t_local = t_local;
            live.loop_count = loop_count;
            let override_active = live
                .override_visible_until_ms
                .is_some_and(|until| now_ms < until);
            if !override_active {
                live.override_visible_until_ms = None;
            }
            if live.phase_reset_at_ms.is_some_and(|until| now_ms >= until) {
                live.phase_reset_at_ms = None;
                live.phase = if live.hovered {
                    TrackInteractionPhase::Hover
                } else {
                    TrackInteractionPhase::Idle
                };
            }
            live.visible = track_visibility(tr, t_local) || override_active;
            let (cx, cy) = track_center(tr, t_local);
            live.cx = cx + live.drag_dx;
            live.cy = cy + live.drag_dy;

            fire_sounds_between(
                tr,
                ti,
                prev_t,
                t_local,
                loop_count,
                &mut self.fired_sound_keys,
                sounds,
            );
        }
    }

    /// Handle pointer hover, click, and drag events from the overlay surface.
    ///
    /// Returns `true` if track visibility, position, or phase changed.
    pub fn handle_overlay_input(
        &mut self,
        now_ms: i64,
        pack: &PackRuntime,
        event: &OverlayInputEvent,
        interactive_override: bool,
        sounds: &mut Vec<SoundEvent>,
    ) -> bool {
        match *event {
            OverlayInputEvent::HoverEnter { track, .. } => {
                let Some(tr) = pack.tracks.get(track) else {
                    return false;
                };
                if !interactive_override
                    && !tr.interactive
                    && !tr.draggable
                    && tr.triggers.is_empty()
                {
                    return false;
                }
                if let Some(live) = self.tracks.get_mut(track) {
                    live.hovered = true;
                    if live.phase == TrackInteractionPhase::Idle {
                        live.phase = TrackInteractionPhase::Hover;
                    }
                }
                self.log(now_ms, format!("hover enter '{}'", tr.name));
                self.fire_interaction_triggers(
                    now_ms,
                    pack,
                    track,
                    InteractionKind::HoverEnter,
                    sounds,
                );
                true
            }
            OverlayInputEvent::HoverLeave { track } => {
                let Some(tr) = pack.tracks.get(track) else {
                    return false;
                };
                if let Some(live) = self.tracks.get_mut(track) {
                    live.hovered = false;
                    if live.phase == TrackInteractionPhase::Hover {
                        live.phase = TrackInteractionPhase::Idle;
                    }
                }
                self.fire_interaction_triggers(
                    now_ms,
                    pack,
                    track,
                    InteractionKind::HoverLeave,
                    sounds,
                );
                let _ = tr;
                true
            }
            OverlayInputEvent::PointerDown { track, button, .. } => {
                let Some(tr) = pack.tracks.get(track) else {
                    return false;
                };
                if let Some(live) = self.tracks.get_mut(track) {
                    live.pressed = true;
                    live.phase =
                        if button == MouseButton::Left && (tr.draggable || interactive_override) {
                            TrackInteractionPhase::Dragging
                        } else {
                            TrackInteractionPhase::Click
                        };
                    live.phase_reset_at_ms = Some(now_ms + 350);
                }
                let kind = match button {
                    MouseButton::Left => InteractionKind::ClickLeft,
                    MouseButton::Right => InteractionKind::ClickRight,
                    MouseButton::Middle => InteractionKind::ClickLeft,
                };
                self.log(now_ms, format!("{button:?} click '{}'", tr.name));
                self.fire_interaction_triggers(now_ms, pack, track, kind, sounds);
                if button == MouseButton::Left && (tr.draggable || interactive_override) {
                    self.fire_interaction_triggers(
                        now_ms,
                        pack,
                        track,
                        InteractionKind::DragStart,
                        sounds,
                    );
                }
                true
            }
            OverlayInputEvent::PointerUp { track, button, .. } => {
                let Some(tr) = pack.tracks.get(track) else {
                    return false;
                };
                let was_dragging = self
                    .tracks
                    .get(track)
                    .is_some_and(|l| l.phase == TrackInteractionPhase::Dragging);
                if let Some(live) = self.tracks.get_mut(track) {
                    live.pressed = false;
                    live.phase = if live.hovered {
                        TrackInteractionPhase::Hover
                    } else {
                        TrackInteractionPhase::Idle
                    };
                }
                if button == MouseButton::Left && was_dragging {
                    self.fire_interaction_triggers(
                        now_ms,
                        pack,
                        track,
                        InteractionKind::DragEnd,
                        sounds,
                    );
                }
                let _ = tr;
                true
            }
            OverlayInputEvent::DragMove { track, dx, dy } => {
                let Some(tr) = pack.tracks.get(track) else {
                    return false;
                };
                if !tr.draggable && !interactive_override {
                    return false;
                }
                if let Some(live) = self.tracks.get_mut(track) {
                    live.drag_dx += dx;
                    live.drag_dy += dy;
                    live.cx += dx;
                    live.cy += dy;
                    live.phase = TrackInteractionPhase::Dragging;
                    live.phase_reset_at_ms = None;
                }
                true
            }
        }
    }

    fn fire_interaction_triggers(
        &mut self,
        now_ms: i64,
        pack: &PackRuntime,
        track: usize,
        kind: InteractionKind,
        sounds: &mut Vec<SoundEvent>,
    ) {
        let Some(tr) = pack.tracks.get(track) else {
            return;
        };
        for trig in &tr.triggers {
            if trig.event != kind {
                continue;
            }
            if let Some(src) = &trig.sound {
                sounds.push(SoundEvent {
                    source: src.clone(),
                    volume: trig.volume,
                    label: trig.label.clone(),
                });
            }
            if let Some(target_idx) = trig.target_track {
                if let Some(target_live) = self.tracks.get_mut(target_idx) {
                    let dur = trig.duration_ms.unwrap_or(1_200).max(100);
                    target_live.override_visible_until_ms = Some(now_ms + dur);
                    target_live.visible = true;
                }
            }
            if let Some(state_name) = &trig.next_state {
                if let Some(live) = self.tracks.get_mut(track) {
                    live.phase = match state_name.to_ascii_lowercase().as_str() {
                        "hover" => TrackInteractionPhase::Hover,
                        "click" => TrackInteractionPhase::Click,
                        "drag" | "dragging" => TrackInteractionPhase::Dragging,
                        _ => TrackInteractionPhase::Idle,
                    };
                    if let Some(dur) = trig.duration_ms {
                        live.phase_reset_at_ms = Some(now_ms + dur.max(50));
                    }
                }
            }
            self.log(now_ms, format!("trigger {}", trig.label));
        }
    }
}

fn resolve_sound_source(
    raw_path: &str,
    embedded_sounds: &HashMap<String, Vec<u8>>,
    pack_dir: &std::path::Path,
) -> Option<SoundSource> {
    let base = raw_path
        .replace('\\', "/")
        .rsplit('/')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    if let Some(bytes) = embedded_sounds.get(&base) {
        return Some(SoundSource::Bytes(
            Arc::new(bytes.clone()),
            raw_path.to_string(),
        ));
    }
    let direct = PathBuf::from(raw_path);
    if direct.is_file() {
        return Some(SoundSource::File(direct));
    }
    let sibling = pack_dir.join(&base);
    if sibling.is_file() {
        return Some(SoundSource::File(sibling));
    }
    None
}

// ---------------------------------------------------------------------------
// Track evaluation (ported from mdaa_runner)
// ---------------------------------------------------------------------------

pub fn track_loop_length_ms(tr: &TrackRuntime) -> i64 {
    let mut mx = 0i64;
    for a in &tr.actions {
        let t = a.t_ms.max(0);
        if a.kind == "move" {
            mx = mx.max(t + a.dur_ms.max(0));
        } else {
            mx = mx.max(t);
        }
    }
    mx
}

pub fn track_visibility(tr: &TrackRuntime, t_ms: i64) -> bool {
    let mut visible = tr.start_visible;
    for &i in &tr.by_time {
        let a = &tr.actions[i];
        if a.t_ms > t_ms {
            break;
        }
        match a.kind.as_str() {
            "hide" => visible = false,
            "show" => visible = true,
            _ => {}
        }
    }
    visible
}

/// Returns the *centre* of the animation at `t_ms` (screen coordinates), or
/// `None` when the track has no move actions.
pub fn track_position(tr: &TrackRuntime, t_ms: i64) -> Option<(f32, f32)> {
    let moves: Vec<&Action> = tr
        .by_time
        .iter()
        .map(|&i| &tr.actions[i])
        .filter(|a| a.kind == "move" && a.x.is_some() && a.y.is_some())
        .collect();
    let base = moves
        .iter()
        .find(|a| a.t_ms == 0)
        .copied()
        .or_else(|| moves.first().copied())?;
    if t_ms <= base.t_ms {
        return Some((base.x.unwrap_or(0.0) as f32, base.y.unwrap_or(0.0) as f32));
    }

    let mut idx = 0usize;
    for (i, a) in moves.iter().enumerate() {
        if a.t_ms <= t_ms {
            idx = i;
        } else {
            break;
        }
    }
    let cur = moves[idx];
    let cur_d = cur.dur_ms.max(0);
    let (x1, y1) = (cur.x.unwrap_or(0.0) as f32, cur.y.unwrap_or(0.0) as f32);
    if cur_d == 0 {
        return Some((x1, y1));
    }
    let prev = if idx > 0 { moves[idx - 1] } else { cur };
    let (x0, y0) = (prev.x.unwrap_or(0.0) as f32, prev.y.unwrap_or(0.0) as f32);
    let u = (((t_ms - cur.t_ms) as f32) / cur_d as f32).clamp(0.0, 1.0);
    Some((x0 + (x1 - x0) * u, y0 + (y1 - y0) * u))
}

/// Position the reference runtime gives a track with no move actions: the
/// widget is created at `(200, 200)` top-left and never moved.
pub fn track_default_center(tr: &TrackRuntime) -> (f32, f32) {
    if tr.asset_w > 0.0 && tr.asset_h > 0.0 {
        (200.0 + tr.asset_w / 2.0, 200.0 + tr.asset_h / 2.0)
    } else {
        (200.0, 200.0)
    }
}

/// Centre used for drawing, with the reference default for static tracks.
pub fn track_center(tr: &TrackRuntime, t_ms: i64) -> (f32, f32) {
    track_position(tr, t_ms).unwrap_or_else(|| track_default_center(tr))
}

fn fire_sounds_between(
    tr: &TrackRuntime,
    track_index: usize,
    t0: i64,
    t1: i64,
    loop_count: i64,
    fired: &mut HashSet<String>,
    out: &mut Vec<SoundEvent>,
) {
    if tr.actions.is_empty() {
        return;
    }
    let start = t0.min(t1);
    let end = t0.max(t1);
    for (idx, a) in tr.actions.iter().enumerate() {
        if a.kind != "sound" {
            continue;
        }
        let at = a.t_ms.max(0);
        if at < start || at > end {
            continue;
        }
        let Some(source) = tr.sounds.get(&idx) else {
            continue;
        };
        let key = format!("{}|{}|{}|{}", tr.id, loop_count, idx, at);
        if !fired.insert(key) {
            continue;
        }
        out.push(SoundEvent {
            source: source.clone(),
            volume: a.volume.clamp(0.0, 1.0) as f32,
            label: format!("{} @{}ms", tr.name, at),
        });
        let _ = track_index;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mdaa::{Action, MatchSettings};

    fn track_with_actions(actions: Vec<Action>) -> TrackRuntime {
        let mut by_time: Vec<usize> = (0..actions.len()).collect();
        by_time.sort_by_key(|&i| actions[i].t_ms);
        TrackRuntime {
            id: "t".into(),
            name: "t".into(),
            start_visible: true,
            actions,
            by_time,
            asset_w: 100.0,
            asset_h: 50.0,
            asset_source: String::new(),
            frame_count: 1,
            sounds: HashMap::new(),
            interactive: false,
            draggable: false,
            triggers: Vec::new(),
            chroma_key: None,
        }
    }

    fn mv(t: i64, x: f32, y: f32, dur: i64) -> Action {
        Action {
            t_ms: t,
            kind: "move".into(),
            x: Some(x as f64),
            y: Some(y as f64),
            dur_ms: dur,
            ..Default::default()
        }
    }

    fn simple_pack(cfg: MatchCfg) -> PackRuntime {
        PackRuntime {
            id: "p".into(),
            name: "p".into(),
            path: PathBuf::new(),
            cfg,
            regions: vec![RegionRuntime {
                id: "r1".into(),
                name: "r1".into(),
                x: 10.0,
                y: 20.0,
                w: 30.0,
                h: 40.0,
                anchor: None,
                seq: Vec::new(),
                clip_frames: 1,
                anchor_index: 0,
            }],
            tracks: vec![track_with_actions(vec![
                mv(0, 100.0, 100.0, 0),
                mv(1000, 300.0, 100.0, 1000),
            ])],
            fps: 30.0,
            start_index: 0,
            end_index: None,
            frame_count: 1,
            speed_mult: 1.0,
            anim_speed: 1.0,
            warnings: Vec::new(),
        }
    }

    fn default_cfg() -> MatchCfg {
        MatchCfg::from_pack(
            &crate::mdaa::Pack {
                match_cfg: MatchSettings::default(),
                ..Default::default()
            },
            &Default::default(),
        )
    }

    #[test]
    fn visibility_follows_show_hide() {
        let tr = track_with_actions(vec![
            mv(0, 0.0, 0.0, 0),
            Action {
                t_ms: 100,
                kind: "hide".into(),
                ..Default::default()
            },
            Action {
                t_ms: 200,
                kind: "show".into(),
                ..Default::default()
            },
        ]);
        assert!(track_visibility(&tr, 0));
        assert!(!track_visibility(&tr, 150));
        assert!(track_visibility(&tr, 250));
    }

    #[test]
    fn movement_is_centred_and_interpolated() {
        let tr = track_with_actions(vec![mv(0, 100.0, 100.0, 0), mv(1000, 300.0, 100.0, 1000)]);
        // A move action at `t_ms` starts moving towards its target at `t_ms`
        // and arrives after `dur_ms` (the loop length is `t_ms + dur_ms`).
        assert_eq!(track_position(&tr, 0), Some((100.0, 100.0)));
        assert_eq!(track_position(&tr, 500), Some((100.0, 100.0)));
        assert_eq!(track_position(&tr, 1000), Some((100.0, 100.0)));
        assert_eq!(track_position(&tr, 1500), Some((200.0, 100.0)));
        assert_eq!(track_position(&tr, 2000), Some((300.0, 100.0)));
    }

    #[test]
    fn loop_length_uses_move_duration() {
        let tr = track_with_actions(vec![mv(0, 0.0, 0.0, 0), mv(100, 10.0, 10.0, 500)]);
        assert_eq!(track_loop_length_ms(&tr), 600);
    }

    #[test]
    fn activation_requires_start_frames_and_cooldown() {
        let cfg = default_cfg();
        let pack = simple_pack(cfg.clone());
        let mut st = LiveState::new(&pack);
        let opts = RunOpts::default();
        let mut sounds = Vec::new();

        st.begin(&pack, 0);
        // start_frames=3 by default
        for i in 0..2 {
            st.tick(i * 60, &pack, &opts, &[Some(0.99)], false, &mut sounds);
        }
        assert!(!st.active);
        st.tick(120, &pack, &opts, &[Some(0.99)], false, &mut sounds);
        assert!(st.active);
        assert_eq!(st.fired_count, 1);

        // Stays active while detected.
        st.tick(1000, &pack, &opts, &[Some(0.99)], false, &mut sounds);
        assert!(st.active);
        // Stops after grace (250 ms) with no detection.
        st.tick(1100, &pack, &opts, &[Some(0.0)], false, &mut sounds);
        st.tick(1500, &pack, &opts, &[Some(0.0)], false, &mut sounds);
        assert!(!st.active);
    }

    #[test]
    fn simulate_forces_activation() {
        let pack = simple_pack(default_cfg());
        let mut st = LiveState::new(&pack);
        let opts = RunOpts::default();
        let mut sounds = Vec::new();
        st.begin(&pack, 0);
        for i in 0..3 {
            st.tick(i * 60, &pack, &opts, &[Some(0.0)], true, &mut sounds);
        }
        assert!(st.active);
    }

    #[test]
    fn interactive_hover_click_and_drag_update_state_and_sounds() {
        let mut pack = simple_pack(default_cfg());
        pack.regions.clear();
        pack.tracks[0].interactive = true;
        pack.tracks[0].draggable = true;
        pack.tracks[0].triggers.push(ResolvedTrigger {
            event: InteractionKind::ClickLeft,
            sound: Some(SoundSource::Bytes(
                Arc::new(vec![1, 2, 3]),
                "tap.wav".into(),
            )),
            volume: 0.8,
            label: "tap".into(),
            target_track: None,
            duration_ms: Some(200),
            next_state: Some("click".into()),
        });

        let mut st = LiveState::new(&pack);
        let opts = RunOpts::default();
        let mut sounds = Vec::new();
        st.begin(&pack, 0);
        st.tick(0, &pack, &opts, &[], false, &mut sounds);
        assert!(st.active);
        assert_eq!(st.tracks[0].phase, TrackInteractionPhase::Idle);

        assert!(st.handle_overlay_input(
            10,
            &pack,
            &OverlayInputEvent::HoverEnter {
                track: 0,
                x: 100.0,
                y: 100.0,
            },
            false,
            &mut sounds,
        ));
        assert_eq!(st.tracks[0].phase, TrackInteractionPhase::Hover);

        assert!(st.handle_overlay_input(
            20,
            &pack,
            &OverlayInputEvent::PointerDown {
                track: 0,
                button: MouseButton::Left,
                x: 100.0,
                y: 100.0,
            },
            false,
            &mut sounds,
        ));
        assert_eq!(sounds.len(), 1);
        assert_eq!(sounds[0].label, "tap");
        assert_eq!(st.tracks[0].phase, TrackInteractionPhase::Click);

        assert!(st.handle_overlay_input(
            30,
            &pack,
            &OverlayInputEvent::DragMove {
                track: 0,
                dx: 25.0,
                dy: -10.0,
            },
            false,
            &mut sounds,
        ));
        assert_eq!(st.tracks[0].phase, TrackInteractionPhase::Dragging);

        assert!(st.handle_overlay_input(
            40,
            &pack,
            &OverlayInputEvent::PointerUp {
                track: 0,
                button: MouseButton::Left,
                x: 125.0,
                y: 90.0,
            },
            false,
            &mut sounds,
        ));
        st.tick(250, &pack, &opts, &[], false, &mut sounds);
        assert_eq!(st.tracks[0].cx, 125.0);
        assert_eq!(st.tracks[0].cy, 90.0);
        assert_eq!(st.tracks[0].phase, TrackInteractionPhase::Hover);
    }
}
