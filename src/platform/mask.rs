//! Alpha-mask generation, Wayland input-region rectangle merging, and
//! pixel-accurate reverse-Z hit testing for interactive overlay sprites.

use super::{OverlayAssetFrames, OverlayScene};

/// Default alpha threshold (`>= 16` out of `255`) for considering a sprite pixel opaque.
pub const DEFAULT_ALPHA_THRESHOLD: u8 = 16;

/// Coarse block size (in source texture pixels) for Wayland `wl_region` rectangles.
/// Keeps compositor rectangle counts small while closely hugging the sprite silhouette.
pub const DEFAULT_MASK_BLOCK: u32 = 8;

/// Integer rectangle in pixel or surface-local logical coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InputRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

/// Precomputed opacity contour and 1-bit pixel hit mask for a single sprite frame.
#[derive(Debug, Clone)]
pub struct AlphaMask {
    pub width: u32,
    pub height: u32,
    /// Merged opaque rectangles in source image pixel coordinates.
    pub rects: Vec<InputRect>,
    /// Packed 1-bit-per-pixel opacity bitmap (`width * height` bits, row-major).
    bits: Vec<u8>,
}

impl AlphaMask {
    /// Build an [`AlphaMask`] from an RGBA8 image buffer.
    pub fn from_rgba(width: u32, height: u32, rgba: &[u8], threshold: u8, block_size: u32) -> Self {
        let w = width as usize;
        let h = height as usize;
        if w == 0 || h == 0 || rgba.len() < w * h * 4 {
            return Self {
                width,
                height,
                rects: Vec::new(),
                bits: Vec::new(),
            };
        }

        let total_px = w * h;
        let mut bits = vec![0u8; total_px.div_ceil(8)];
        let (rgba_chunks, _) = rgba[..total_px * 4].as_chunks::<4>();
        for (i, px) in rgba_chunks.iter().enumerate() {
            if px[3] >= threshold {
                bits[i >> 3] |= 1 << (i & 7);
            }
        }

        let block = block_size.max(1) as usize;
        let cols = w.div_ceil(block);
        let rows = h.div_ceil(block);

        // Compute horizontal opaque runs per block row, then merge adjacent rows
        // that share the exact same [x, w) span to minimize Wayland region rects.
        let mut active: Vec<InputRect> = Vec::new();
        let mut completed: Vec<InputRect> = Vec::new();

        for by in 0..rows {
            let py0 = by * block;
            let py1 = (py0 + block).min(h);
            let rh = (py1 - py0) as i32;

            let mut row_runs: Vec<(i32, i32)> = Vec::new();
            let mut run_start: Option<usize> = None;

            for bx in 0..cols {
                let px0 = bx * block;
                let px1 = (px0 + block).min(w);
                let mut opaque = false;
                'scan: for y in py0..py1 {
                    let row_off = y * w;
                    for x in px0..px1 {
                        let idx = row_off + x;
                        if (bits[idx >> 3] & (1 << (idx & 7))) != 0 {
                            opaque = true;
                            break 'scan;
                        }
                    }
                }
                match (opaque, run_start) {
                    (true, None) => run_start = Some(px0),
                    (false, Some(x0)) => {
                        row_runs.push((x0 as i32, (px0 - x0) as i32));
                        run_start = None;
                    }
                    _ => {}
                }
            }
            if let Some(x0) = run_start {
                row_runs.push((x0 as i32, (w - x0) as i32));
            }

            let mut next_active: Vec<InputRect> = Vec::with_capacity(row_runs.len());
            for (rx, rw) in row_runs {
                if let Some(pos) = active
                    .iter()
                    .position(|r| r.x == rx && r.w == rw && r.y + r.h == py0 as i32)
                {
                    let mut merged = active.swap_remove(pos);
                    merged.h += rh;
                    next_active.push(merged);
                } else {
                    next_active.push(InputRect {
                        x: rx,
                        y: py0 as i32,
                        w: rw,
                        h: rh,
                    });
                }
            }
            completed.append(&mut active);
            active = next_active;
        }
        completed.extend(active);

        Self {
            width,
            height,
            rects: completed,
            bits,
        }
    }

    /// Return `true` if normalized coordinates `(u, v)` in `[0.0, 1.0)` hit an opaque pixel.
    pub fn is_opaque_uv(&self, u: f32, v: f32) -> bool {
        if self.width == 0 || self.height == 0 || self.bits.is_empty() {
            return false;
        }
        if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
            return false;
        }
        let px = ((u * self.width as f32).floor() as u32).min(self.width - 1) as usize;
        let py = ((v * self.height as f32).floor() as u32).min(self.height - 1) as usize;
        let idx = py * self.width as usize + px;
        (self.bits[idx >> 3] & (1 << (idx & 7))) != 0
    }
}

/// Compute surface-local input rectangles for all visible interactive tracks on one output.
///
/// An empty return vector means the entire surface should pass pointer events through.
pub fn build_input_rects_for_surface(
    scene: &OverlayScene,
    assets: &[Option<OverlayAssetFrames>],
    surface_origin: (f32, f32),
    surface_size: (i32, i32),
) -> Vec<InputRect> {
    if !scene.enabled || surface_size.0 <= 0 || surface_size.1 <= 0 {
        return Vec::new();
    }

    let mut rects = Vec::new();
    for track in &scene.tracks {
        let interactive =
            !track.click_through && (scene.interactive_mode || track.interactive || track.draggable);
        if !track.visible || !interactive || track.w < 1.0 || track.h < 1.0 {
            continue;
        }

        let left = track.cx - track.w * 0.5 - surface_origin.0;
        let top = track.cy - track.h * 0.5 - surface_origin.1;
        let right = left + track.w;
        let bottom = top + track.h;

        if right <= 0.0
            || bottom <= 0.0
            || left >= surface_size.0 as f32
            || top >= surface_size.1 as f32
        {
            continue;
        }

        let mask = track
            .asset_index
            .and_then(|ai| assets.get(ai))
            .and_then(|a| a.as_ref())
            .and_then(|a| a.frame(track.frame_index))
            .map(|f| &f.mask);

        match mask {
            Some(mask) if mask.width > 0 && mask.height > 0 => {
                let sx = track.w / mask.width as f32;
                let sy = track.h / mask.height as f32;
                for r in &mask.rects {
                    let rx0 = (left + r.x as f32 * sx).floor() as i32;
                    let ry0 = (top + r.y as f32 * sy).floor() as i32;
                    let rx1 = (left + (r.x + r.w) as f32 * sx).ceil() as i32;
                    let ry1 = (top + (r.y + r.h) as f32 * sy).ceil() as i32;

                    let cx0 = rx0.max(0);
                    let cy0 = ry0.max(0);
                    let cx1 = rx1.min(surface_size.0);
                    let cy1 = ry1.min(surface_size.1);
                    if cx1 > cx0 && cy1 > cy0 {
                        rects.push(InputRect {
                            x: cx0,
                            y: cy0,
                            w: cx1 - cx0,
                            h: cy1 - cy0,
                        });
                    }
                }
            }
            _ => {
                let cx0 = (left.floor() as i32).max(0);
                let cy0 = (top.floor() as i32).max(0);
                let cx1 = (right.ceil() as i32).min(surface_size.0);
                let cy1 = (bottom.ceil() as i32).min(surface_size.1);
                if cx1 > cx0 && cy1 > cy0 {
                    rects.push(InputRect {
                        x: cx0,
                        y: cy0,
                        w: cx1 - cx0,
                        h: cy1 - cy0,
                    });
                }
            }
        }
    }

    rects
}

/// Hit-test visible interactive tracks at global logical desktop coordinates `(gx, gy)`
/// in reverse draw order (topmost visible sprite wins).
pub fn hit_test_scene(
    scene: &OverlayScene,
    assets: &[Option<OverlayAssetFrames>],
    gx: f32,
    gy: f32,
) -> Option<usize> {
    if !scene.enabled {
        return None;
    }

    for track in scene.tracks.iter().rev() {
        let interactive =
            !track.click_through && (scene.interactive_mode || track.interactive || track.draggable);
        if !track.visible || !interactive || track.w < 1.0 || track.h < 1.0 {
            continue;
        }
        let left = track.cx - track.w * 0.5;
        let top = track.cy - track.h * 0.5;
        let u = (gx - left) / track.w;
        let v = (gy - top) / track.h;
        if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
            continue;
        }

        let opaque = track
            .asset_index
            .and_then(|ai| assets.get(ai))
            .and_then(|a| a.as_ref())
            .and_then(|a| a.frame(track.frame_index))
            .map(|f| f.mask.is_opaque_uv(u, v))
            .unwrap_or(true);

        if opaque {
            return Some(track.track_index);
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::{OverlayFrameData, OverlayLayer, OverlayTrackDraw};
    use std::sync::Arc;

    fn solid_rect_rgba(w: u32, h: u32, rx: u32, ry: u32, rw: u32, rh: u32) -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in ry..(ry + rh).min(h) {
            for x in rx..(rx + rw).min(w) {
                let off = ((y * w + x) * 4) as usize;
                buf[off] = 255;
                buf[off + 3] = 255;
            }
        }
        buf
    }

    #[test]
    fn alpha_mask_merges_vertical_runs_and_hit_tests_transparent_gaps() {
        let rgba = solid_rect_rgba(32, 32, 8, 8, 16, 16);
        let mask = AlphaMask::from_rgba(32, 32, &rgba, DEFAULT_ALPHA_THRESHOLD, 8);
        assert_eq!(
            mask.rects,
            vec![InputRect {
                x: 8,
                y: 8,
                w: 16,
                h: 16
            }]
        );
        assert!(!mask.is_opaque_uv(0.1, 0.1));
        assert!(mask.is_opaque_uv(0.5, 0.5));
        assert!(!mask.is_opaque_uv(0.9, 0.9));
    }

    #[test]
    fn surface_input_rects_empty_when_not_interactive() {
        let rgba = solid_rect_rgba(16, 16, 0, 0, 16, 16);
        let mask = AlphaMask::from_rgba(16, 16, &rgba, DEFAULT_ALPHA_THRESHOLD, 8);
        let assets = vec![Some(OverlayAssetFrames::from_frames(vec![
            OverlayFrameData {
                w: 16,
                h: 16,
                rgba: Arc::from(rgba),
                delay_ms: 33,
                mask,
            },
        ]))];
        let scene = OverlayScene {
            enabled: true,
            opacity: 1.0,
            show_regions: false,
            interactive_mode: false,
            layer: OverlayLayer::Overlay,
            power_save: true,
            tracks: vec![OverlayTrackDraw {
                track_index: 0,
                visible: true,
                interactive: false,
                draggable: false,
                cx: 100.0,
                cy: 100.0,
                w: 16.0,
                h: 16.0,
                asset_index: Some(0),
                frame_index: 0,
                chroma_key: None,
                ..Default::default()
            }],
            regions: Vec::new(),
        };

        assert!(build_input_rects_for_surface(&scene, &assets, (0.0, 0.0), (800, 600)).is_empty());
        assert_eq!(hit_test_scene(&scene, &assets, 100.0, 100.0), None);
    }

    #[test]
    fn hit_test_prefers_topmost_opaque_track() {
        let full = solid_rect_rgba(16, 16, 0, 0, 16, 16);
        let ring = solid_rect_rgba(16, 16, 0, 0, 4, 4);
        let assets = vec![
            Some(OverlayAssetFrames::from_frames(vec![OverlayFrameData {
                w: 16,
                h: 16,
                rgba: Arc::from(full.clone()),
                delay_ms: 33,
                mask: AlphaMask::from_rgba(16, 16, &full, DEFAULT_ALPHA_THRESHOLD, 4),
            }])),
            Some(OverlayAssetFrames::from_frames(vec![OverlayFrameData {
                w: 16,
                h: 16,
                rgba: Arc::from(ring.clone()),
                delay_ms: 33,
                mask: AlphaMask::from_rgba(16, 16, &ring, DEFAULT_ALPHA_THRESHOLD, 4),
            }])),
        ];
        let scene = OverlayScene {
            enabled: true,
            opacity: 1.0,
            show_regions: false,
            interactive_mode: true,
            layer: OverlayLayer::Overlay,
            power_save: true,
            tracks: vec![
                OverlayTrackDraw {
                    track_index: 0,
                    visible: true,
                    interactive: true,
                    draggable: false,
                    cx: 100.0,
                    cy: 100.0,
                    w: 16.0,
                    h: 16.0,
                    asset_index: Some(0),
                    frame_index: 0,
                    chroma_key: None,
                    ..Default::default()
                },
                OverlayTrackDraw {
                    track_index: 1,
                    visible: true,
                    interactive: true,
                    draggable: false,
                    cx: 100.0,
                    cy: 100.0,
                    w: 16.0,
                    h: 16.0,
                    asset_index: Some(1),
                    frame_index: 0,
                    chroma_key: None,
                    ..Default::default()
                },
            ],
            regions: Vec::new(),
        };

        // Top-left pixel is opaque in track 1 -> hits track 1.
        assert_eq!(hit_test_scene(&scene, &assets, 93.0, 93.0), Some(1));
        // Center pixel is transparent in track 1 -> falls through to track 0.
        assert_eq!(hit_test_scene(&scene, &assets, 100.0, 100.0), Some(0));

        // Click-through track ignores pointer hits even when interactive_mode = true.
        let mut passthrough_scene = scene;
        passthrough_scene.tracks[1].click_through = true;
        assert_eq!(
            hit_test_scene(&passthrough_scene, &assets, 93.0, 93.0),
            Some(0)
        );
    }
}
