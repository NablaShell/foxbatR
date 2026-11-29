//! `anima-runner` — a clean-room, cross-platform runtime for AnimaEngine
//! `.mdaa` animation packs.
//!
//! The crate is split so the format/runtime layers are usable without a GUI:
//!
//! * [`npy`] / [`mdaa`] — read `.mdaa` archives and their NPY frame tensors.
//! * [`matcher`] — reference-vs-live frame scoring (aHash / NCC).
//! * [`runtime`] — trigger state machine, sequencer, track actions, sounds.
//! * [`capture`] — xcap-backed screen grabbing.
//! * [`app`] — egui front-end (control window + click-through overlays).

pub mod ai_ui;
pub mod app;
pub mod audio;
pub use app::AnimaApp;
pub mod capture;
pub mod i18n;
pub mod matcher;
pub mod mdaa;
pub mod mintera;
pub mod npy;
pub mod platform;
pub mod runtime;
pub mod scene;
pub mod settings;
pub mod workshop;

use std::fmt::Write as _;
use std::path::Path;

use anyhow::Result;

use crate::mdaa::{MatchCfg, RefMode};
use crate::runtime::{LiveState, RunOpts};

/// Human-readable pack summary used by `anima-runner --inspect <file>`.
///
/// It also runs a self-match sanity check (each reference frame against itself),
/// which catches broken NPY/NPZ decoding and matcher regressions.
pub fn inspect(path: impl AsRef<Path>) -> Result<String> {
    inspect_with_assets(path, None)
}

/// Like [`inspect`], but resolves missing assets from an extra archive/folder.
pub fn inspect_with_assets(path: impl AsRef<Path>, assets: Option<&Path>) -> Result<String> {
    let path = path.as_ref();
    let raw = mdaa::load_pack(path, assets)?;
    let cfg = MatchCfg::from_pack(&raw.pack, &raw.meta);
    let mut out = String::new();

    let _ = writeln!(out, "pack:      {} ({})", raw.pack.name, raw.pack.id);
    let _ = writeln!(out, "file:      {}", raw.path.display());
    if let Some(assets) = assets {
        let _ = writeln!(out, "assets:    {}", assets.display());
    }
    let _ = writeln!(
        out,
        "event:     fps={:.2} frames={} clip={}..{}",
        raw.pack.event.fps,
        raw.pack.event.frame_count,
        raw.pack.event.start_index,
        raw.pack
            .event
            .end_index
            .map(|v| v.to_string())
            .unwrap_or_else(|| "end".to_string())
    );
    let _ = writeln!(
        out,
        "matcher:   mode={:?} threshold={:.2} agg={:?}",
        cfg.mode, cfg.threshold, cfg.agg
    );
    let _ = writeln!(
        out,
        "trigger:   start_frames={} cooldown={}ms (from {:?}) stop_on_mismatch={} grace={}ms",
        cfg.start_frames,
        cfg.cooldown_ms,
        cfg.cooldown_from,
        cfg.stop_on_mismatch,
        cfg.stop_grace_ms
    );
    let _ = writeln!(
        out,
        "reference: {:?} frame={} seq_len={} seq_step={} loop_delay={}ms",
        cfg.ref_mode, cfg.ref_frame_index, cfg.seq_len, cfg.seq_step, cfg.loop_delay_ms
    );
    let _ = writeln!(
        out,
        "speed:     runtime x{:.2}   animation x{:.2}",
        raw.meta.speed_mult.unwrap_or(1.0),
        raw.meta.anim_speed_mult.unwrap_or(1.0)
    );
    let _ = writeln!(out, "regions:   {}", raw.pack.regions.len());
    let _ = writeln!(out, "tracks:    {}", raw.pack.animations.len());

    let _ = writeln!(out, "\nregions:");
    let mut self_match_ok = true;
    for (i, region) in raw.pack.regions.iter().enumerate() {
        let label = if region.name.is_empty() {
            region.id.as_str()
        } else {
            region.name.as_str()
        };
        let clip = raw.clips.get(i).and_then(|c| c.as_ref());
        match clip {
            None => {
                self_match_ok = false;
                let _ = writeln!(
                    out,
                    "  #{i:<2} {label:<20} {:.0}x{:.0} @ ({:.0},{:.0})  frames=MISSING",
                    region.w, region.h, region.x, region.y
                );
            }
            Some(clip) => {
                let idx = if clip.frames.is_empty() {
                    0
                } else {
                    cfg.ref_frame_index.min(clip.frames.len() - 1)
                };
                let mut score_txt = String::from("n/a");
                if !clip.frames.is_empty() {
                    let f = &clip.frames[idx];
                    let feat = matcher::features(&f.data, f.w, f.h);
                    let s = matcher::score_features(&feat, &feat, cfg.mode);
                    if s < 0.999 {
                        self_match_ok = false;
                    }
                    score_txt = format!("self-match {s:.3}");
                }
                let mode_txt = match cfg.ref_mode {
                    RefMode::Anchor => format!("anchor@{idx}"),
                    RefMode::Sequencer => format!(
                        "seq {}x{} from {}",
                        cfg.seq_len.min(clip.frames.len()),
                        cfg.seq_step,
                        cfg.ref_frame_index
                    ),
                };
                let _ = writeln!(
                    out,
                    "  #{i:<2} {label:<20} {:.0}x{:.0} @ ({:.0},{:.0})  frames={:<4} {mode_txt:<20} {score_txt}",
                    region.w,
                    region.h,
                    region.x,
                    region.y,
                    clip.frames.len(),
                );
            }
        }
    }

    let _ = writeln!(out, "\ntracks:");
    for (i, track) in raw.pack.animations.iter().enumerate() {
        let label = if track.name.is_empty() {
            track.id.as_str()
        } else {
            track.name.as_str()
        };
        let asset = raw.assets.get(i).and_then(|a| a.as_ref());
        let (frames, size) = match asset {
            Some(a) => (
                a.frames.len(),
                a.frames
                    .first()
                    .map(|f| format!("{}x{}", f.w, f.h))
                    .unwrap_or_else(|| "?".into()),
            ),
            None => (0, "unavailable".to_string()),
        };
        let _ = writeln!(
            out,
            "  #{i:<2} {label:<20} actions={:<3} asset={size:<10} frames={frames:<3} start_visible={} path={}",
            track.actions.len(),
            track.start_visible,
            track.asset_path
        );
    }

    if raw.warnings.is_empty() {
        let _ = writeln!(out, "\nno warnings");
    } else {
        let _ = writeln!(out, "\nwarnings ({}):", raw.warnings.len());
        for warning in &raw.warnings {
            let _ = writeln!(out, "  - {warning}");
        }
    }

    let _ = writeln!(
        out,
        "\nself-match: {}",
        if self_match_ok { "OK" } else { "FAILED" }
    );

    Ok(out)
}

/// Headless trigger simulation: forces detections and prints the resulting
/// state, track positions and sounds.  Useful for smoke-testing packs on a
/// machine without a display.
pub fn simulate(path: impl AsRef<Path>, seconds: f32) -> Result<String> {
    simulate_with_assets(path, None, seconds)
}

/// Like [`simulate`], but resolves missing assets from an extra archive/folder.
pub fn simulate_with_assets(
    path: impl AsRef<Path>,
    assets: Option<&Path>,
    seconds: f32,
) -> Result<String> {
    let raw = mdaa::load_pack(path, assets)?;
    let (rt, _assets) = runtime::build_runtime(raw);
    let mut state = LiveState::new(&rt);
    let opts = RunOpts::default();
    let mut out = String::new();
    let step_ms = 50i64;
    let total_ms = (seconds.max(0.1) * 1000.0) as i64;

    state.begin(&rt, 0);
    let mut sounds = Vec::new();
    let mut was_active = false;
    for now in (0..=total_ms).step_by(step_ms as usize) {
        let scores = vec![None; rt.regions.len()];
        state.tick(now, &rt, &opts, &scores, true, &mut sounds);
        if state.active != was_active {
            was_active = state.active;
            state.log(now, format!("active={}", state.active));
        }
        if now % 250 == 0 && state.active {
            let _ = writeln!(out, "{now:>6} ms  active");
            for (i, track) in rt.tracks.iter().enumerate() {
                let live = state.tracks.get(i).copied().unwrap_or_default();
                let _ = writeln!(
                    out,
                    "         {:<16} visible={:<5} t={:>5} ms  pos=({:.0},{:.0})",
                    track.name, live.visible, live.t_local, live.cx, live.cy
                );
            }
        }
        for sound in sounds.drain(..) {
            let _ = writeln!(out, "{now:>6} ms  sound: {}", sound.label);
        }
    }

    let _ = writeln!(out, "\nevents:");
    for event in &state.events {
        let _ = writeln!(out, "  {event}");
    }

    Ok(out)
}
