//! Animation & runtime repaint scheduler for energy-efficient rendering.
//!
//! Instead of spinning at maximum refresh rate via unconditional repaints,
//! the scheduler computes the exact millisecond delay until the next frame
//! change, move interpolation step, or capture tick.

use std::time::Duration;

use crate::runtime::{self, LiveState, PackRuntime};

/// Maximum update interval while a `move` action is actively interpolating.
const MOVE_STEP_MS: u64 = 16;

/// Reduced refresh period (1 FPS) when an overlay is occluded in power-save mode.
pub const OCCLUDED_THROTTLE_MS: u64 = 1000;

/// Timing metadata for a decoded sprite animation, decoupled from GUI textures.
#[derive(Debug, Clone)]
pub struct AnimTiming {
    pub delays_ms: Vec<u32>,
    pub total_ms: u64,
}

impl AnimTiming {
    pub fn from_delays(delays: &[u32]) -> Self {
        let delays_ms: Vec<u32> = delays
            .iter()
            .map(|&d| if d == 0 { 100 } else { d.max(10) })
            .collect();
        let total_ms = delays_ms.iter().map(|d| *d as u64).sum::<u64>().max(1);
        Self {
            delays_ms,
            total_ms,
        }
    }

    /// Pick `(frame_index, next_frame_in)` from an elapsed [`Duration`].
    /// Returns `None` for static single-frame assets.
    pub fn sample_elapsed(&self, elapsed: Duration, anim_speed: f32) -> (usize, Option<Duration>) {
        let t_ms = elapsed.as_millis().min(i64::MAX as u128) as i64;
        let (idx, next_ms) = self.sample(t_ms, anim_speed);
        (idx, next_ms.map(Duration::from_millis))
    }

    /// Pick `(frame_index, ms_until_next_frame_at_1x_speed)`.
    pub fn sample(&self, t_ms: i64, anim_speed: f32) -> (usize, Option<u64>) {
        if self.delays_ms.is_empty() {
            return (0, None);
        }
        if self.delays_ms.len() == 1 {
            return (0, None);
        }
        let speed = if anim_speed.is_finite() && anim_speed > 0.0 {
            anim_speed as f64
        } else {
            1.0
        };
        let scaled = ((t_ms.max(0) as f64) * speed).floor() as u64;
        let t = scaled % self.total_ms.max(1);

        let mut acc = 0u64;
        for (i, &delay) in self.delays_ms.iter().enumerate() {
            let d = delay as u64;
            acc += d;
            if t < acc {
                let remaining_scaled = (acc - t).max(1);
                let wall_ms = ((remaining_scaled as f64) / speed).ceil().max(4.0) as u64;
                return (i, Some(wall_ms));
            }
        }
        (self.delays_ms.len() - 1, Some(16))
    }
}

/// Compute how long until the overlay image needs its next redraw.
///
/// Returns `None` when the overlay is static (no visible animating tracks or
/// active motion), so the compositor/renderer can stay completely idle.
pub fn next_overlay_frame_delay(
    state: &LiveState,
    pack: &PackRuntime,
    timings: &[Option<&AnimTiming>],
    anim_speed: f32,
    timeline_speed: f32,
    overlay_enabled: bool,
    occluded_power_save: bool,
) -> Option<Duration> {
    if !overlay_enabled || !state.running || !state.active {
        return None;
    }

    let mut min_ms: Option<u64> = None;
    let spd = if timeline_speed.is_finite() && timeline_speed > 0.0 {
        timeline_speed as f64
    } else {
        1.0
    };

    for (i, tr) in pack.tracks.iter().enumerate() {
        let Some(live) = state.tracks.get(i) else {
            continue;
        };
        if !live.visible {
            continue;
        }

        if let Some(Some(timing)) = timings.get(i) {
            let (_, next_anim) = timing.sample(live.t_local, anim_speed);
            if let Some(ms) = next_anim {
                min_ms = Some(min_ms.map_or(ms, |cur| cur.min(ms)));
            }
        }

        if track_has_active_motion(tr, live.t_local) || track_has_upcoming_action(tr, live.t_local)
        {
            let step = if track_has_active_motion(tr, live.t_local) {
                MOVE_STEP_MS
            } else {
                next_action_delay_ms(tr, live.t_local, spd).unwrap_or(100)
            };
            min_ms = Some(min_ms.map_or(step, |cur| cur.min(step)));
        }
    }

    let delay_ms = min_ms?;
    if occluded_power_save {
        Some(Duration::from_millis(delay_ms.max(OCCLUDED_THROTTLE_MS)))
    } else {
        Some(Duration::from_millis(delay_ms))
    }
}

/// Compute the repaint delay for the control window + fallback viewports.
pub fn next_root_repaint_delay(
    running: bool,
    capture_interval_ms: i64,
    overlay_delay: Option<Duration>,
    preview_visible: bool,
) -> Option<Duration> {
    let mut best: Option<Duration> = None;

    if running {
        let cap = Duration::from_millis(capture_interval_ms.max(16) as u64);
        best = Some(cap);
    }

    if let Some(ov) = overlay_delay {
        best = Some(best.map_or(ov, |b| b.min(ov)));
    } else if running && preview_visible {
        // Keep preview score bars updated at capture cadence even when sprites are static.
        let cap = Duration::from_millis(capture_interval_ms.max(16) as u64);
        best = Some(best.map_or(cap, |b| b.min(cap)));
    }

    best
}

fn track_has_active_motion(tr: &runtime::TrackRuntime, t_ms: i64) -> bool {
    tr.actions
        .iter()
        .any(|a| a.kind == "move" && a.dur_ms > 0 && t_ms >= a.t_ms && t_ms < a.t_ms + a.dur_ms)
}

fn track_has_upcoming_action(tr: &runtime::TrackRuntime, t_ms: i64) -> bool {
    tr.actions.iter().any(|a| a.t_ms > t_ms)
}

fn next_action_delay_ms(tr: &runtime::TrackRuntime, t_ms: i64, speed: f64) -> Option<u64> {
    let next_t = tr
        .actions
        .iter()
        .filter(|a| a.t_ms > t_ms)
        .map(|a| a.t_ms)
        .min()?;
    let dt = (next_t - t_ms).max(1) as f64;
    Some((dt / speed).ceil().max(8.0) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mdaa::{Action, MatchCfg, Meta, Pack};
    use crate::runtime::{LiveState, PackRuntime, TrackLive, TrackRuntime};
    use std::collections::HashMap;
    use std::path::PathBuf;

    fn dummy_pack(actions: Vec<Action>) -> PackRuntime {
        PackRuntime {
            id: "test".into(),
            name: "Test".into(),
            path: PathBuf::new(),
            cfg: MatchCfg::from_pack(&Pack::default(), &Meta::default()),
            regions: Vec::new(),
            tracks: vec![TrackRuntime {
                id: "t0".into(),
                name: "track".into(),
                start_visible: true,
                actions,
                by_time: Vec::new(),
                asset_w: 64.0,
                asset_h: 64.0,
                asset_source: String::new(),
                frame_count: 1,
                sounds: HashMap::new(),
                interactive: false,
                draggable: false,
                triggers: Vec::new(),
                chroma_key: None,
            }],
            fps: 30.0,
            start_index: 0,
            end_index: None,
            frame_count: 0,
            speed_mult: 1.0,
            anim_speed: 1.0,
            warnings: Vec::new(),
        }
    }

    #[test]
    fn static_single_frame_without_motion_is_idle() {
        let pack = dummy_pack(Vec::new());
        let mut state = LiveState::new(&pack);
        state.running = true;
        state.active = true;
        state.tracks = vec![TrackLive {
            visible: true,
            t_local: 100,
            ..Default::default()
        }];
        let timing = AnimTiming::from_delays(&[100]);
        let delay =
            next_overlay_frame_delay(&state, &pack, &[Some(&timing)], 1.0, 1.0, true, false);
        assert_eq!(delay, None);
    }

    #[test]
    fn animated_frames_compute_exact_next_frame_delay() {
        let pack = dummy_pack(Vec::new());
        let mut state = LiveState::new(&pack);
        state.running = true;
        state.active = true;
        state.tracks = vec![TrackLive {
            visible: true,
            t_local: 30,
            ..Default::default()
        }];
        let timing = AnimTiming::from_delays(&[50, 100]);
        let delay =
            next_overlay_frame_delay(&state, &pack, &[Some(&timing)], 1.0, 1.0, true, false);
        assert_eq!(delay, Some(Duration::from_millis(20)));

        let occluded =
            next_overlay_frame_delay(&state, &pack, &[Some(&timing)], 1.0, 1.0, true, true);
        assert_eq!(occluded, Some(Duration::from_millis(OCCLUDED_THROTTLE_MS)));
    }
}
