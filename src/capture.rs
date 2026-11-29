//! Cross-platform screen capture for trigger regions (via `xcap`).
//!
//! Coordinates inside `.mdaa` come from Qt and are *logical* global pixels
//! (the reference runtime multiplies by `devicePixelRatio` before grabbing).
//! `xcap` reports monitors in physical pixels, so we convert with the monitor
//! scale factor and crop relative to the monitor origin.
//!
//! Capture runs on a dedicated thread with a one-slot request queue: the UI
//! always works with the freshest available screenshot instead of blocking on
//! `XGetImage`.

use std::sync::mpsc::Receiver;

use anyhow::{anyhow, Result};
use xcap::Monitor;

use crate::mdaa::RgbFrame;

#[derive(Debug, Clone)]
pub struct MonitorInfo {
    pub name: String,
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
    pub scale: f32,
    pub primary: bool,
}

impl MonitorInfo {
    /// Physical → logical rectangle.
    pub fn logical_rect(&self) -> (f32, f32, f32, f32) {
        let s = if self.scale > 0.0 { self.scale } else { 1.0 };
        (
            self.x as f32 / s,
            self.y as f32 / s,
            self.w as f32 / s,
            self.h as f32 / s,
        )
    }
}

/// A region to grab, in logical (Qt) screen coordinates.
#[derive(Debug, Clone, Copy)]
pub struct CaptureSpec {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// Plain monitor list (safe to send to the UI thread).
pub fn list_monitors() -> Result<Vec<MonitorInfo>> {
    let monitors = Monitor::all().map_err(|e| anyhow!("enumerate monitors: {e}"))?;
    let mut out = Vec::with_capacity(monitors.len());
    for m in monitors {
        out.push(MonitorInfo {
            name: m.name().unwrap_or_else(|_| "monitor".into()),
            x: m.x().unwrap_or(0),
            y: m.y().unwrap_or(0),
            w: m.width().unwrap_or(0),
            h: m.height().unwrap_or(0),
            scale: m.scale_factor().unwrap_or(1.0),
            primary: m.is_primary().unwrap_or(false),
        });
    }
    if out.is_empty() {
        return Err(anyhow!("no monitors reported by the capture backend"));
    }
    Ok(out)
}

pub struct Capturer {
    monitors: Vec<Monitor>,
}

impl Capturer {
    pub fn new() -> Result<Self> {
        let monitors = Monitor::all().map_err(|e| anyhow!("enumerate monitors: {e}"))?;
        if monitors.is_empty() {
            return Err(anyhow!("no monitors available"));
        }
        Ok(Self { monitors })
    }

    fn monitor_index_at(&self, cx: f64, cy: f64) -> Option<usize> {
        for (i, m) in self.monitors.iter().enumerate() {
            let scale = m.scale_factor().unwrap_or(1.0).max(0.01) as f64;
            let mx = m.x().unwrap_or(0) as f64 / scale;
            let my = m.y().unwrap_or(0) as f64 / scale;
            let mw = m.width().unwrap_or(0) as f64 / scale;
            let mh = m.height().unwrap_or(0) as f64 / scale;
            if cx >= mx && cx < mx + mw && cy >= my && cy < my + mh {
                return Some(i);
            }
        }
        None
    }

    pub fn capture_spec(&self, spec: &CaptureSpec) -> Result<RgbFrame> {
        if spec.w <= 1.0 || spec.h <= 1.0 {
            return Err(anyhow!("region is too small ({:.0}x{:.0})", spec.w, spec.h));
        }
        let cx = spec.x + spec.w / 2.0;
        let cy = spec.y + spec.h / 2.0;
        let idx = self.monitor_index_at(cx, cy).unwrap_or(0);
        let monitor = &self.monitors[idx];

        let scale = monitor.scale_factor().unwrap_or(1.0).max(0.01) as f64;
        let mon_x = monitor.x().unwrap_or(0) as f64;
        let mon_y = monitor.y().unwrap_or(0) as f64;
        let mon_w = monitor.width().unwrap_or(0) as f64;
        let mon_h = monitor.height().unwrap_or(0) as f64;

        let mut px = (spec.x * scale).round() - mon_x;
        let mut py = (spec.y * scale).round() - mon_y;
        let mut pw = (spec.w * scale).round().max(1.0);
        let mut ph = (spec.h * scale).round().max(1.0);

        // Clamp into the monitor.  A partially off-screen region keeps the
        // visible part; matching still works because thumbnails are resized.
        if px < 0.0 {
            pw += px;
            px = 0.0;
        }
        if py < 0.0 {
            ph += py;
            py = 0.0;
        }
        pw = pw.min(mon_w - px).max(1.0);
        ph = ph.min(mon_h - py).max(1.0);

        let img = monitor
            .capture_region(px as u32, py as u32, pw as u32, ph as u32)
            .map_err(|e| anyhow!("capture_region failed: {e}"))?;

        let (w, h) = (img.width() as usize, img.height() as usize);
        let mut data = Vec::with_capacity(w * h * 3);
        for p in img.pixels() {
            data.extend_from_slice(&[p[0], p[1], p[2]]);
        }
        Ok(RgbFrame { w, h, data })
    }

    pub fn capture_specs(&self, specs: &[CaptureSpec]) -> Vec<Result<RgbFrame>> {
        specs.iter().map(|s| self.capture_spec(s)).collect()
    }
}

pub type CaptureSender = std::sync::mpsc::SyncSender<Vec<CaptureSpec>>;
pub type CaptureReceiver = Receiver<Vec<Result<RgbFrame>>>;

/// Start the capture thread.  The third tuple element describes why capture is
/// unavailable when it could not be initialized.
pub fn start_worker() -> (CaptureSender, CaptureReceiver, Option<String>) {
    let (tx_req, rx_req) = std::sync::mpsc::sync_channel::<Vec<CaptureSpec>>(1);
    let (tx_res, rx_res) = std::sync::mpsc::sync_channel::<Vec<Result<RgbFrame>>>(1);

    match Capturer::new() {
        Ok(capturer) => {
            let spawned = std::thread::Builder::new()
                .name("anima-capture".to_string())
                .spawn(move || {
                    while let Ok(specs) = rx_req.recv() {
                        let frames = capturer.capture_specs(&specs);
                        // Keep only the newest result if the UI is behind.
                        let _ = tx_res.try_send(frames);
                    }
                });
            let err = match spawned {
                Ok(_) => None,
                Err(err) => Some(format!("cannot spawn capture thread: {err}")),
            };
            (tx_req, rx_res, err)
        }
        Err(err) => (tx_req, rx_res, Some(format!("{err:#}"))),
    }
}
