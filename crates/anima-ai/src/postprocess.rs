//! Mask post-processing (Gaussian edge smoothing, fractional-pixel erode/dilate,
//! smoothstep, edge color decontamination) and uniform multi-frame auto-cropping.

/// User-facing parameters for mask post-processing and edge cleanup.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MattingParams {
    /// Center alpha threshold (`0.10..=0.90`) separating foreground from background.
    pub threshold: f32,
    /// Soft transition width around `threshold` (`0.00..=0.50`).
    /// Automatically computes `low = threshold - feather / 2`, `high = threshold + feather / 2`.
    pub feather: f32,
    /// Fractional edge shrink in pixels (`0.0..=5.0`, or negative to expand) via
    /// Gaussian blur + threshold shift before smoothstep.
    pub edge_shrink_px: f32,
    /// Replace edge background spill in semi-transparent pixels (`0.05 < a < 0.95`)
    /// using nearby dense foreground color.
    pub decontaminate: bool,
    /// Temporal EMA blend weight (`0.0..=0.95`, `0.0` = disabled) carried across
    /// consecutive animation/video frames to suppress frame-to-frame mask flicker.
    pub temporal_ema: f32,
}

impl Default for MattingParams {
    fn default() -> Self {
        Self {
            threshold: 0.50,
            feather: 0.16,
            edge_shrink_px: 0.6,
            decontaminate: true,
            temporal_ema: 0.35,
        }
    }
}

/// Frame-to-frame Exponential Moving Average (EMA) state for raw `[0.0, 1.0]` alpha masks.
#[derive(Debug, Default, Clone)]
pub struct TemporalMaskEma {
    prev_mask: Vec<f32>,
    w: u32,
    h: u32,
}

impl TemporalMaskEma {
    pub fn reset(&mut self) {
        self.prev_mask.clear();
        self.w = 0;
        self.h = 0;
    }

    /// Blend `current_mask` (`w * h`) in-place with the previous frame's smoothed mask:
    /// `out = current * (1 - strength) + prev * strength`.
    pub fn apply(&mut self, current_mask: &mut [f32], w: u32, h: u32, strength: f32) {
        let total = (w as usize).saturating_mul(h as usize);
        if total == 0 || current_mask.len() < total {
            return;
        }
        let s = strength.clamp(0.0, 0.95);
        if s <= 0.001 || self.w != w || self.h != h || self.prev_mask.len() != total {
            self.prev_mask.resize(total, 0.0);
            self.prev_mask.copy_from_slice(&current_mask[..total]);
            self.w = w;
            self.h = h;
            return;
        }
        let cur_weight = 1.0 - s;
        for (cur, prev) in current_mask[..total]
            .iter_mut()
            .zip(self.prev_mask.iter_mut())
        {
            let blended = (*cur * cur_weight + *prev * s).clamp(0.0, 1.0);
            *cur = blended;
            *prev = blended;
        }
    }
}

impl MattingParams {
    /// Derive `(low, high)` smoothstep thresholds from `threshold` and `feather`.
    #[inline]
    pub fn smoothstep_bounds(&self) -> (f32, f32) {
        let t = self.threshold.clamp(0.05, 0.95);
        let f = self.feather.clamp(0.0, 0.8);
        let low = (t - f * 0.5).clamp(0.0, 0.99);
        let high = (t + f * 0.5).clamp((low + 0.004).min(1.0), 1.0);
        (low, high)
    }
}

/// One processed RGBA frame with its display duration in milliseconds.
#[derive(Debug, Clone)]
pub struct ProcessedFrame {
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
    pub delay_ms: u32,
}

impl ProcessedFrame {
    /// Display duration of this frame as a [`std::time::Duration`].
    pub fn delay(&self) -> std::time::Duration {
        std::time::Duration::from_millis(self.delay_ms as u64)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CropRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// Hermite smoothstep interpolation in `[0.0, 1.0]`.
#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Apply 3x3 morphological minimum filter `radius` times to erode foreground halos.
pub fn erode_alpha(mask: &mut [f32], w: usize, h: usize, radius: u8) {
    if radius == 0 || w == 0 || h == 0 || mask.len() < w * h {
        return;
    }
    let mut scratch = vec![0.0f32; w * h];
    for _ in 0..radius {
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let mut m = 1.0f32;
                for ny in y0..=y1 {
                    let row = ny * w;
                    for nx in x0..=x1 {
                        m = m.min(mask[row + nx]);
                    }
                }
                scratch[y * w + x] = m;
            }
        }
        mask[..w * h].copy_from_slice(&scratch);
    }
}

/// Fast separable Gaussian blur on a `[0.0, 1.0]` `f32` mask with normalized boundaries.
pub fn gaussian_blur_f32(mask: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let total = w * h;
    if total == 0 || mask.len() < total {
        return Vec::new();
    }
    if sigma <= 0.1 {
        return mask[..total].iter().map(|&v| v.clamp(0.0, 1.0)).collect();
    }

    let radius = (sigma * 2.5).ceil().clamp(1.0, 12.0) as isize;
    let inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma);
    let mut kernel = Vec::with_capacity((radius * 2 + 1) as usize);
    for k in -radius..=radius {
        let fk = k as f32;
        kernel.push((-fk * fk * inv_two_sigma2).exp());
    }

    let mut horiz = vec![0.0f32; total];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut sum = 0.0f32;
            let mut w_sum = 0.0f32;
            let x_min = (x as isize - radius).max(0) as usize;
            let x_max = (x as isize + radius).min(w as isize - 1) as usize;
            for nx in x_min..=x_max {
                let k = kernel[(nx as isize - x as isize + radius) as usize];
                sum += mask[row + nx].clamp(0.0, 1.0) * k;
                w_sum += k;
            }
            horiz[row + x] = if w_sum > 0.0 { sum / w_sum } else { 0.0 };
        }
    }

    let mut out = vec![0.0f32; total];
    for y in 0..h {
        let y_min = (y as isize - radius).max(0) as usize;
        let y_max = (y as isize + radius).min(h as isize - 1) as usize;
        for x in 0..w {
            let mut sum = 0.0f32;
            let mut w_sum = 0.0f32;
            for ny in y_min..=y_max {
                let k = kernel[(ny as isize - y as isize + radius) as usize];
                sum += horiz[ny * w + x] * k;
                w_sum += k;
            }
            out[y * w + x] = if w_sum > 0.0 {
                (sum / w_sum).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
    }
    out
}

#[inline]
fn normal_cdf_pos(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 approximation for 0.5 * erfc(-x / sqrt(2)).
    let z = (x.max(0.0)) / std::f32::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    let erfc_z = poly * (-z * z).exp();
    (1.0 - 0.5 * erfc_z).clamp(0.5, 0.995)
}

/// Apply fractional-pixel edge smoothing and shrink/expand (`blur + threshold shift`)
/// to a raw `[0.0, 1.0]` mask *before* `smoothstep`, preserving fine hair and tips.
pub fn erode_soft_f32(raw_mask: &[f32], w: usize, h: usize, shrink_px: f32) -> Vec<f32> {
    let total = w * h;
    if total == 0 || raw_mask.len() < total {
        return Vec::new();
    }
    let abs_px = shrink_px.abs().min(8.0);
    // Light blur even at shrink=0 softens mask-upscale staircasing cleanly.
    let sigma = (0.45 + abs_px * 0.38).clamp(0.45, 2.8);
    let mut alpha = gaussian_blur_f32(&raw_mask[..total], w, h, sigma);

    if abs_px > 0.01 {
        let shift = (normal_cdf_pos(abs_px / sigma) - 0.5).clamp(0.0, 0.48);
        let denom = (1.0 - shift).max(0.05);
        if shrink_px > 0.0 {
            for a in &mut alpha {
                *a = ((*a - shift) / denom).clamp(0.0, 1.0);
            }
        } else {
            for a in &mut alpha {
                *a = (*a / denom).clamp(0.0, 1.0);
            }
        }
    }
    alpha
}

/// Apply pre-blur fractional shrink, `smoothstep(low, high)`, and edge color decontamination
/// (`0.05 < alpha < 0.95`) onto an RGBA buffer.
pub fn apply_mask_and_decontaminate(
    rgba: &mut [u8],
    raw_mask: &[f32],
    w: usize,
    h: usize,
    params: &MattingParams,
) {
    let total = w * h;
    if total == 0 || rgba.len() < total * 4 || raw_mask.len() < total {
        return;
    }

    let (low, high) = params.smoothstep_bounds();
    let mut alpha = erode_soft_f32(&raw_mask[..total], w, h, params.edge_shrink_px);
    for a in &mut alpha {
        *a = smoothstep(low, high, *a);
    }

    // Color decontamination: for semi-transparent edge pixels (0.05 < a < 0.95),
    // borrow foreground RGB from nearby dense foreground pixels so the old backdrop doesn't glow.
    if params.decontaminate {
        let orig = rgba[..total * 4].to_vec();
        for y in 0..h {
            let y0 = y.saturating_sub(3);
            let y1 = (y + 3).min(h - 1);
            for x in 0..w {
                let idx = y * w + x;
                let a = alpha[idx];
                let off = idx * 4;
                if a <= 0.01 {
                    rgba[off] = 0;
                    rgba[off + 1] = 0;
                    rgba[off + 2] = 0;
                    rgba[off + 3] = 0;
                    continue;
                }
                if a > 0.05 && a < 0.95 {
                    let x0 = x.saturating_sub(3);
                    let x1 = (x + 3).min(w - 1);
                    let mut sum_r = 0.0f32;
                    let mut sum_g = 0.0f32;
                    let mut sum_b = 0.0f32;
                    let mut w_sum = 0.0f32;
                    for ny in y0..=y1 {
                        let dy = ny as isize - y as isize;
                        for nx in x0..=x1 {
                            let nidx = ny * w + nx;
                            let na = alpha[nidx];
                            if na >= 0.90 {
                                let dx = nx as isize - x as isize;
                                let wt = na / ((dx * dx + dy * dy + 1) as f32);
                                let noff = nidx * 4;
                                sum_r += orig[noff] as f32 * wt;
                                sum_g += orig[noff + 1] as f32 * wt;
                                sum_b += orig[noff + 2] as f32 * wt;
                                w_sum += wt;
                            }
                        }
                    }
                    if w_sum > 0.0 {
                        let mix = (1.0 - a).clamp(0.0, 0.92);
                        let fg_r = sum_r / w_sum;
                        let fg_g = sum_g / w_sum;
                        let fg_b = sum_b / w_sum;
                        rgba[off] = (orig[off] as f32 * (1.0 - mix) + fg_r * mix)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                        rgba[off + 1] = (orig[off + 1] as f32 * (1.0 - mix) + fg_g * mix)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                        rgba[off + 2] = (orig[off + 2] as f32 * (1.0 - mix) + fg_b * mix)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                    }
                }
                rgba[off + 3] = (a * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    } else {
        for (i, &a) in alpha.iter().enumerate() {
            let off = i * 4;
            if a <= 0.01 {
                rgba[off] = 0;
                rgba[off + 1] = 0;
                rgba[off + 2] = 0;
                rgba[off + 3] = 0;
            } else {
                rgba[off + 3] = (a * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Auto-crop transparent borders uniformly across ALL frames of an animation
/// so the character never jitters between frames.
pub fn trim_transparent_frames(
    frames: &mut [ProcessedFrame],
    alpha_threshold: u8,
    pad_px: u32,
    even_dims: bool,
) -> Option<CropRect> {
    if frames.is_empty() {
        return None;
    }
    let full_w = frames[0].w;
    let full_h = frames[0].h;
    if full_w == 0 || full_h == 0 {
        return None;
    }

    let mut min_x = full_w;
    let mut min_y = full_h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut any_opaque = false;

    for frame in frames.iter() {
        if frame.w != full_w || frame.h != full_h {
            continue;
        }
        let w = frame.w as usize;
        let h = frame.h as usize;
        if frame.rgba.len() < w * h * 4 {
            continue;
        }
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                if frame.rgba[(row + x) * 4 + 3] >= alpha_threshold {
                    any_opaque = true;
                    min_x = min_x.min(x as u32);
                    min_y = min_y.min(y as u32);
                    max_x = max_x.max(x as u32);
                    max_y = max_y.max(y as u32);
                }
            }
        }
    }

    if !any_opaque {
        return None;
    }

    let x0 = min_x.saturating_sub(pad_px);
    let y0 = min_y.saturating_sub(pad_px);
    let mut x1 = (max_x + 1 + pad_px).min(full_w);
    let mut y1 = (max_y + 1 + pad_px).min(full_h);

    if even_dims {
        let cw = x1 - x0;
        let ch = y1 - y0;
        if cw % 2 == 1 {
            if x1 < full_w {
                x1 += 1;
            } else if x0 > 0 {
                // adjust below
            }
        }
        if ch % 2 == 1 && y1 < full_h {
            y1 += 1;
        }
    }

    let cw = (x1 - x0).max(1);
    let ch = (y1 - y0).max(1);
    let cw = if even_dims && cw > 1 { cw & !1 } else { cw };
    let ch = if even_dims && ch > 1 { ch & !1 } else { ch };

    if x0 == 0 && y0 == 0 && cw == full_w && ch == full_h {
        return Some(CropRect {
            x: 0,
            y: 0,
            w: full_w,
            h: full_h,
        });
    }

    for frame in frames.iter_mut() {
        if frame.w != full_w || frame.h != full_h {
            continue;
        }
        let mut cropped = vec![0u8; (cw * ch * 4) as usize];
        for row in 0..ch {
            let src_start = (((y0 + row) * full_w + x0) * 4) as usize;
            let src_end = src_start + (cw * 4) as usize;
            let dst_start = (row * cw * 4) as usize;
            let dst_end = dst_start + (cw * 4) as usize;
            cropped[dst_start..dst_end].copy_from_slice(&frame.rgba[src_start..src_end]);
        }
        frame.w = cw;
        frame.h = ch;
        frame.rgba = cropped;
    }

    Some(CropRect {
        x: x0,
        y: y0,
        w: cw,
        h: ch,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothstep_clamps_and_interpolates() {
        assert_eq!(smoothstep(0.15, 0.85, 0.0), 0.0);
        assert_eq!(smoothstep(0.15, 0.85, 0.15), 0.0);
        assert!((smoothstep(0.15, 0.85, 0.5) - 0.5).abs() < 1e-5);
        assert_eq!(smoothstep(0.15, 0.85, 1.0), 1.0);
    }

    #[test]
    fn auto_crop_uses_union_bounds_across_frames() {
        let mut f0 = vec![0u8; 16 * 16 * 4];
        // Frame 0 opaque pixel at (4, 5)
        let o0 = (5 * 16 + 4) * 4;
        f0[o0..o0 + 4].copy_from_slice(&[255, 0, 0, 255]);

        let mut f1 = vec![0u8; 16 * 16 * 4];
        // Frame 1 opaque pixel at (9, 10)
        let o1 = (10 * 16 + 9) * 4;
        f1[o1..o1 + 4].copy_from_slice(&[0, 255, 0, 255]);

        let mut frames = vec![
            ProcessedFrame {
                w: 16,
                h: 16,
                rgba: f0,
                delay_ms: 50,
            },
            ProcessedFrame {
                w: 16,
                h: 16,
                rgba: f1,
                delay_ms: 50,
            },
        ];

        let rect = trim_transparent_frames(&mut frames, 8, 1, false).expect("crop rect");
        assert_eq!(
            rect,
            CropRect {
                x: 3,
                y: 4,
                w: 8,
                h: 8
            }
        );
        assert_eq!(frames[0].w, 8);
        assert_eq!(frames[0].h, 8);
        assert_eq!(frames[1].w, 8);
        assert_eq!(frames[1].h, 8);
    }

    #[test]
    fn fractional_erode_preserves_interior_and_shrinks_edge_monotonically() {
        // 24x24 white square on [4..20, 4..20]
        let mut mask = vec![0.0f32; 24 * 24];
        for y in 4..20 {
            for x in 4..20 {
                mask[y * 24 + x] = 1.0;
            }
        }
        let s0 = erode_soft_f32(&mask, 24, 24, 0.0);
        let s1 = erode_soft_f32(&mask, 24, 24, 1.5);
        // Deep interior stays 1.0 even after erosion.
        assert!(s0[12 * 24 + 12] > 0.99);
        assert!(s1[12 * 24 + 12] > 0.99);
        // Border pixel shrinks smoothly when shrink_px increases.
        assert!(s1[4 * 24 + 12] < s0[4 * 24 + 12]);
    }

    #[test]
    fn smoothstep_bounds_derived_from_threshold_and_feather() {
        let p = MattingParams {
            threshold: 0.6,
            feather: 0.2,
            edge_shrink_px: 1.0,
            decontaminate: true,
            ..Default::default()
        };
        let (low, high) = p.smoothstep_bounds();
        assert!((low - 0.5).abs() < 1e-5);
        assert!((high - 0.7).abs() < 1e-5);
    }

    #[test]
    fn temporal_ema_smooths_flicker_and_resets_on_dimension_change() {
        let mut ema = TemporalMaskEma::default();
        let mut f0 = vec![1.0, 0.0, 0.5, 1.0];
        ema.apply(&mut f0, 2, 2, 0.5);
        assert_eq!(f0, vec![1.0, 0.0, 0.5, 1.0]);

        let mut f1 = vec![0.0, 1.0, 0.5, 0.0];
        ema.apply(&mut f1, 2, 2, 0.5);
        assert!((f1[0] - 0.5).abs() < 1e-5);
        assert!((f1[1] - 0.5).abs() < 1e-5);
        assert!((f1[2] - 0.5).abs() < 1e-5);

        // Dimension change resets history instead of panicking or blending stale shape.
        let mut f2 = vec![0.2; 9];
        ema.apply(&mut f2, 3, 3, 0.5);
        assert!((f2[0] - 0.2).abs() < 1e-5);
    }

    #[test]
    fn decontamination_replaces_backdrop_tint_on_semi_transparent_edge() {
        // 6x1 strip: [red fg (alpha=1), red fg, green-tinted semi edge (alpha=0.4), black bg]
        let mut rgba = vec![
            220, 20, 20, 255, // x=0 fg
            220, 20, 20, 255, // x=1 fg
            40, 220, 40, 255, // x=2 semi edge polluted by green screen
            0, 255, 0, 255, // x=3 bg
            0, 255, 0, 255, // x=4 bg
            0, 255, 0, 255, // x=5 bg
        ];
        let raw_mask = [1.0, 1.0, 0.45, 0.0, 0.0, 0.0];
        let params = MattingParams {
            threshold: 0.5,
            feather: 0.3,
            edge_shrink_px: 0.0,
            decontaminate: true,
            ..Default::default()
        };
        apply_mask_and_decontaminate(&mut rgba, &raw_mask, 6, 1, &params);
        // At x=2, green channel is suppressed toward nearby red foreground and alpha < 255.
        assert!(rgba[2 * 4] > rgba[2 * 4 + 1]);
        assert!(rgba[3 * 4 + 3] <= 10);
    }
}
