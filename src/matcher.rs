//! Frame similarity for the trigger engine.
//!
//! The reference runtime (`mdaa_runner.FastSIFTMatcher`) computes
//!
//! * `ahash`: 8x8 average-hash, score = 1 - hamming/64
//! * ORB/SIFT feature ratio (OpenCV)
//! * blends them (`0.75*feat + 0.25*hash` for ORB, `0.85*feat + 0.15*hash` for SIFT)
//!
//! but its own mode mapping sends the default `ORB_HASH` string to the
//! **aHash-only** path.  We reproduce that exactly (`ScoreMode::AHash`) and add
//! an opt-in `Enhanced` mode that replaces ORB with zero-mean normalized
//! cross-correlation (NCC) on a 32x32 thumbnail.  NCC is a good stand-in for the
//! ORB inlier ratio on same-position screen regions and needs no OpenCV.

use crate::mdaa::ScoreMode;

pub const HASH_SIDE: usize = 8;
pub const NCC_SIDE: usize = 32;

#[derive(Debug, Clone)]
pub struct RefFeatures {
    pub ahash: u64,
    pub ncc: Vec<f32>,
}

/// Precomputed reference for one captured frame.
pub fn features(rgb: &[u8], w: usize, h: usize) -> RefFeatures {
    let gray = to_gray(rgb, w, h);
    features_from_gray(&gray, w, h)
}

/// Maximum side used by the reference before hashing (`max_side=360`).
const MAX_SIDE: usize = 360;

fn features_from_gray(gray: &[u8], w: usize, h: usize) -> RefFeatures {
    if w == 0 || h == 0 || gray.len() < w * h {
        return RefFeatures {
            ahash: 0,
            ncc: vec![0.0; NCC_SIDE * NCC_SIDE],
        };
    }

    // The reference runtime downscales the frame so its longest side is at
    // most 360 px, then resizes straight from that image to 8x8 for the
    // average hash.  Mirroring that order keeps hashes (and therefore scores
    // against thresholds stored in old packs) identical.
    let (sw, sh) = capped_size(w, h, MAX_SIDE);
    let scaled = resize_area(gray, w, h, sw, sh);

    let small = resize_f32(&scaled, sw, sh, HASH_SIDE, HASH_SIDE);
    let ahash = hash_from_thumb(&small);

    // Zero-mean, unit-norm vector => dot product == Pearson correlation.
    let thumb = resize_f32(&scaled, sw, sh, NCC_SIDE, NCC_SIDE);
    let ncc = normalize(thumb);

    RefFeatures { ahash, ncc }
}

fn capped_size(w: usize, h: usize, max_side: usize) -> (usize, usize) {
    let longest = w.max(h);
    if longest <= max_side || longest == 0 {
        return (w, h);
    }
    let s = max_side as f32 / longest as f32;
    (
        ((w as f32 * s).round() as usize).max(1),
        ((h as f32 * s).round() as usize).max(1),
    )
}

fn normalize(mut thumb: Vec<f32>) -> Vec<f32> {
    let mean = thumb.iter().sum::<f32>() / thumb.len().max(1) as f32;
    let mut norm = 0.0f32;
    for v in thumb.iter_mut() {
        *v -= mean;
        norm += *v * *v;
    }
    let norm = norm.sqrt();
    if norm > 1e-6 {
        for v in thumb.iter_mut() {
            *v /= norm;
        }
    } else {
        thumb.iter_mut().for_each(|v| *v = 0.0);
    }
    thumb
}

/// Score a live frame against a reference.  Result is in `0.0..=1.0`.
pub fn score(rgb: &[u8], w: usize, h: usize, reference: &RefFeatures, mode: ScoreMode) -> f32 {
    let live = features(rgb, w, h);
    score_features(&live, reference, mode)
}

pub fn score_features(live: &RefFeatures, reference: &RefFeatures, mode: ScoreMode) -> f32 {
    let hash = ahash_score(live.ahash, reference.ahash);
    match mode {
        ScoreMode::AHash => hash,
        ScoreMode::SiftLib => {
            let ncc = ncc_score(&live.ncc, &reference.ncc);
            (0.85 * ncc + 0.15 * hash).clamp(0.0, 1.0)
        }
        ScoreMode::Enhanced => {
            let ncc = ncc_score(&live.ncc, &reference.ncc);
            (0.65 * ncc + 0.35 * hash).clamp(0.0, 1.0)
        }
    }
}

fn ahash_score(a: u64, b: u64) -> f32 {
    let dist = (a ^ b).count_ones() as f32;
    1.0 - dist / 64.0
}

fn ncc_score(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    // Both vectors are roughly unit length when the image has any contrast.
    let mut dot = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
    }
    dot.clamp(0.0, 1.0)
}

fn hash_from_thumb(small: &[f32]) -> u64 {
    let mean = small.iter().sum::<f32>() / small.len().max(1) as f32;
    let mut bits = 0u64;
    for (i, v) in small.iter().enumerate() {
        if *v > mean {
            bits |= 1u64 << i;
        }
    }
    bits
}

pub fn to_gray(rgb: &[u8], w: usize, h: usize) -> Vec<u8> {
    let n = w * h;
    let mut out = Vec::with_capacity(n);
    let src = &rgb[..rgb.len().min(n * 3)];
    let mut i = 0;
    for _ in 0..n {
        if i + 2 < src.len() {
            let r = src[i] as f32;
            let g = src[i + 1] as f32;
            let b = src[i + 2] as f32;
            out.push(
                (0.299 * r + 0.587 * g + 0.114 * b)
                    .round()
                    .clamp(0.0, 255.0) as u8,
            );
        } else {
            out.push(0);
        }
        i += 3;
    }
    out
}

/// Area-average downscale; nearest-neighbour upscale.  Matches OpenCV's
/// `INTER_AREA` closely enough for hashing and NCC.
pub fn resize_area(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let gray: Vec<f32> = src.iter().map(|v| *v as f32).collect();
    resize_f32(&gray, sw, sh, dw, dh)
}

fn resize_f32(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }

    if sw >= dw && sh >= dh {
        // Exact area resampling (OpenCV's INTER_AREA for downscaling): every
        // source pixel contributes by how much of it falls inside the target
        // pixel's footprint.  This matters for non-integer ratios such as
        // 180 -> 8 and keeps our aHash bits identical to the reference.
        let xscale = sw as f64 / dw as f64;
        let yscale = sh as f64 / dh as f64;
        for dy in 0..dh {
            let y0 = dy as f64 * yscale;
            let y1 = ((dy + 1) as f64 * yscale).min(sh as f64);
            let sy0 = (y0.floor() as usize).min(sh - 1);
            let sy1 = (y1.ceil() as usize).min(sh).max(sy0 + 1);
            for dx in 0..dw {
                let x0 = dx as f64 * xscale;
                let x1 = ((dx + 1) as f64 * xscale).min(sw as f64);
                let sx0 = (x0.floor() as usize).min(sw - 1);
                let sx1 = (x1.ceil() as usize).min(sw).max(sx0 + 1);
                let mut sum = 0.0f64;
                let mut wsum = 0.0f64;
                for sy in sy0..sy1 {
                    let wy = (y1.min((sy + 1) as f64) - y0.max(sy as f64)).max(0.0);
                    if wy == 0.0 {
                        continue;
                    }
                    let row = sy * sw;
                    for sx in sx0..sx1 {
                        let wx = (x1.min((sx + 1) as f64) - x0.max(sx as f64)).max(0.0);
                        if wx == 0.0 {
                            continue;
                        }
                        let w = wx * wy;
                        sum += src[row + sx] as f64 * w;
                        wsum += w;
                    }
                }
                out[dy * dw + dx] = if wsum > 0.0 { (sum / wsum) as f32 } else { 0.0 };
            }
        }
    } else {
        // Nearest-neighbour upscale; only relevant for regions smaller than
        // the 8x8 hash thumbnail.
        for dy in 0..dh {
            let sy = (dy * sh / dh).min(sh - 1);
            for dx in 0..dw {
                let sx = (dx * sw / dw).min(sw - 1);
                out[dy * dw + dx] = src[sy * sw + sx];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: usize, h: usize, color: [u8; 3]) -> Vec<u8> {
        color.iter().copied().cycle().take(w * h * 3).collect()
    }

    fn gradient(w: usize, h: usize) -> Vec<u8> {
        let mut data = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let v = ((x * 255 / w.max(1)) as u8).wrapping_add((y * 7) as u8);
                data.extend_from_slice(&[v, v / 2, 255 - v]);
            }
        }
        data
    }

    #[test]
    fn identical_frames_score_one() {
        let img = gradient(64, 48);
        let feat = features(&img, 64, 48);
        assert!((score(&img, 64, 48, &feat, ScoreMode::AHash) - 1.0).abs() < 1e-6);
        assert!((score(&img, 64, 48, &feat, ScoreMode::Enhanced) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn different_frames_score_low() {
        let a = gradient(64, 48);
        let b = solid(64, 48, [10, 200, 40]);
        let feat = features(&a, 64, 48);
        assert!(score(&b, 64, 48, &feat, ScoreMode::Enhanced) < 0.7);
    }

    #[test]
    fn brightness_shift_is_tolerated_by_ncc() {
        let a = gradient(64, 48);
        let mut b = a.clone();
        for v in b.iter_mut() {
            *v = (*v as f32 * 0.9 + 10.0).min(255.0) as u8;
        }
        let feat = features(&a, 64, 48);
        let enhanced = score(&b, 64, 48, &feat, ScoreMode::Enhanced);
        assert!(enhanced > 0.9, "enhanced={enhanced}");
    }

    #[test]
    fn resize_handles_tiny_regions() {
        let img = solid(3, 2, [1, 2, 3]);
        let feat = features(&img, 3, 2);
        assert_eq!(feat.ncc.len(), NCC_SIDE * NCC_SIDE);
    }
}
