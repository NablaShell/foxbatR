//! Unified animation asset decoder (GIF, APNG, WebP, MOF) and sprite-sheet slicer.

use std::collections::HashMap;
use std::io::{BufReader, Cursor, Read};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use image::{AnimationDecoder, DynamicImage, RgbaImage};
use serde::Deserialize;

use crate::pipeline::{
    decode_apng_frames, decode_apng_frames_from_path, decode_webp_bytes,
    downscale_rgba_max_side, AnimationFrame,
};

const MAX_INPUT_BYTES: usize = 1024 * 1024 * 1024;
const MAX_ANIM_FRAMES: usize = 4096;
const MAX_SIDE: u32 = 8192;
const MAX_DECODED_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const AUTO_DOWNSCALE_MAX_SIDE: u32 = 1024;

const MAX_MOF_ENTRIES: usize = 8192;
const MAX_MOF_ENTRY_BYTES: u64 = 64 * 1024 * 1024;
const MAX_MOF_TOTAL_BYTES: u64 = 512 * 1024 * 1024;

/// Cut a sprite-sheet image into frames left-to-right, top-to-bottom using `crop_imm`.
pub fn slice_sprite_sheet(
    img: RgbaImage,
    cols: u32,
    rows: u32,
    max_frames: Option<usize>,
    frame_delay: Duration,
) -> Vec<AnimationFrame> {
    if cols == 0 || rows == 0 {
        return Vec::new();
    }
    let (w, h) = img.dimensions();
    let cell_w = w / cols;
    let cell_h = h / rows;
    if cell_w == 0 || cell_h == 0 {
        return Vec::new();
    }
    let grid_total = (cols as usize).saturating_mul(rows as usize);
    let count = max_frames
        .map(|limit| limit.min(grid_total))
        .unwrap_or(grid_total);
    let delay_ms = frame_delay.as_millis().min(u32::MAX as u128) as u32;

    let mut frames = Vec::with_capacity(count);
    for idx in 0..count {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let x = col * cell_w;
        let y = row * cell_h;
        let sub = image::imageops::crop_imm(&img, x, y, cell_w, cell_h).to_image();
        frames.push(AnimationFrame {
            w: cell_w,
            h: cell_h,
            rgba: sub.into_raw(),
            delay_ms,
        });
    }
    frames
}

/// Unified animation asset decoder supporting GIF, APNG/PNG, WebP, and MOF.
pub fn decode_animation_asset(bytes: &[u8], hint_name: Option<&str>) -> Result<Vec<AnimationFrame>> {
    if bytes.len() > MAX_INPUT_BYTES {
        bail!(
            "animation asset is too large ({} bytes, limit {MAX_INPUT_BYTES})",
            bytes.len()
        );
    }

    let ext = hint_name
        .and_then(|name| Path::new(name).extension())
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();

    if ext == "mof" {
        return decode_mof_bytes(bytes, None);
    }
    if ext == "gif" || is_gif_magic(bytes) {
        return decode_gif_bytes(bytes);
    }
    if ext == "webp" || is_webp_magic(bytes) {
        return decode_webp_asset(bytes);
    }
    if ext == "apng" || ext == "png" || is_png_magic(bytes) {
        return decode_apng_or_static_png(bytes);
    }
    if is_zip_magic(bytes) || is_tar_archive(bytes) {
        return decode_mof_bytes(bytes, None);
    }

    decode_static_image_bytes(bytes)
}

/// Decode an animation asset from disk, supporting `.mof` JSON manifests with relative paths.
pub fn decode_animation_asset_from_path(path: &Path) -> Result<Vec<AnimationFrame>> {
    let meta = std::fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
    if meta.len() > MAX_INPUT_BYTES as u64 {
        bail!(
            "{} is too large ({} bytes, limit {MAX_INPUT_BYTES})",
            path.display(),
            meta.len()
        );
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if ext == "apng" || ext == "png" {
        let frames = decode_apng_frames_from_path(path)?;
        if !frames.is_empty() {
            return Ok(frames
                .into_iter()
                .map(|mut f| {
                    f.delay_ms = normalize_delay_ms(f.delay_ms);
                    f
                })
                .collect());
        }
        let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut reader = image::ImageReader::new(BufReader::new(file))
            .with_guessed_format()
            .with_context(|| format!("cannot inspect {}", path.display()))?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_SIDE);
        limits.max_image_height = Some(MAX_SIDE);
        limits.max_alloc = Some(MAX_DECODED_BYTES);
        reader.limits(limits);
        let img = reader
            .decode()
            .with_context(|| format!("failed to decode {}", path.display()))?
            .to_rgba8();
        return single_frame_from_rgba(img, 33);
    }
    if ext == "gif" {
        let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let decoder = image::codecs::gif::GifDecoder::new(BufReader::new(file))
            .context("invalid GIF header")?;
        return collect_image_decoder_frames(decoder, "GIF");
    }
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if ext == "mof" {
        return decode_mof_bytes(&bytes, path.parent());
    }
    let hint = path.file_name().and_then(|n| n.to_str());
    decode_animation_asset(&bytes, hint)
}

fn is_gif_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 6 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a")
}

fn is_png_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n"
}

fn is_webp_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP"
}

fn is_zip_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 4
        && (&bytes[..4] == b"PK\x03\x04"
            || &bytes[..4] == b"PK\x05\x06"
            || &bytes[..4] == b"PK\x07\x08")
}

fn is_tar_archive(bytes: &[u8]) -> bool {
    if bytes.len() < 512 {
        return false;
    }
    if &bytes[257..262] == b"ustar" {
        return true;
    }
    // Check standard TAR header checksum if ustar magic is absent.
    let Ok(stored_octal) = std::str::from_utf8(&bytes[148..156]) else {
        return false;
    };
    let trimmed = stored_octal.trim_matches(|c: char| c == '\0' || c == ' ');
    let Ok(expected) = u32::from_str_radix(trimmed, 8) else {
        return false;
    };
    let mut sum = 0u32;
    for (i, &b) in bytes[..512].iter().enumerate() {
        sum += if (148..156).contains(&i) { b' ' as u32 } else { b as u32 };
    }
    sum == expected && bytes[0] != 0
}

fn normalize_delay_ms(raw_ms: u32) -> u32 {
    if raw_ms == 0 {
        100
    } else {
        raw_ms.max(10)
    }
}

fn image_frame_delay_ms(frame: &image::Frame) -> u32 {
    let (num, den) = frame.delay().numer_denom_ms();
    let raw_ms = if den == 0 || num == 0 {
        0
    } else {
        (num as f64 / den as f64).round() as u32
    };
    normalize_delay_ms(raw_ms)
}

fn collect_image_decoder_frames<'a, D: AnimationDecoder<'a>>(
    decoder: D,
    label: &str,
) -> Result<Vec<AnimationFrame>> {
    let mut frames = Vec::new();
    let mut total_bytes = 0u64;
    for frame_res in decoder.into_frames() {
        if frames.len() >= MAX_ANIM_FRAMES {
            bail!("{label} exceeds maximum frame count ({MAX_ANIM_FRAMES})");
        }
        let frame = frame_res.with_context(|| format!("failed to decode {label} frame"))?;
        let delay_ms = image_frame_delay_ms(&frame);
        let buf = frame.into_buffer();
        let (w, h) = (buf.width(), buf.height());
        if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE {
            bail!("unsupported {label} frame dimensions {w}x{h}");
        }
        let (out_w, out_h, out_rgba) = if w > AUTO_DOWNSCALE_MAX_SIDE || h > AUTO_DOWNSCALE_MAX_SIDE
        {
            downscale_rgba_max_side(buf.into_raw(), w, h, AUTO_DOWNSCALE_MAX_SIDE)
        } else {
            (w, h, buf.into_raw())
        };
        let frame_bytes = (out_w as u64)
            .checked_mul(out_h as u64)
            .and_then(|v| v.checked_mul(4))
            .context("frame size overflow")?;
        total_bytes = total_bytes
            .checked_add(frame_bytes)
            .context("decoded animation size overflow")?;
        if total_bytes > MAX_DECODED_BYTES {
            bail!("{label} decoded frames exceed {MAX_DECODED_BYTES}-byte limit");
        }
        frames.push(AnimationFrame {
            w: out_w,
            h: out_h,
            rgba: out_rgba,
            delay_ms,
        });
    }
    if frames.is_empty() {
        bail!("{label} produced zero frames");
    }
    Ok(frames)
}

fn decode_gif_bytes(bytes: &[u8]) -> Result<Vec<AnimationFrame>> {
    let decoder = image::codecs::gif::GifDecoder::new(Cursor::new(bytes))
        .context("invalid GIF header")?;
    collect_image_decoder_frames(decoder, "GIF")
}

fn decode_apng_or_static_png(bytes: &[u8]) -> Result<Vec<AnimationFrame>> {
    if is_png_magic(bytes) {
        let frames = decode_apng_frames(bytes)?;
        if !frames.is_empty() {
            return Ok(frames
                .into_iter()
                .map(|mut f| {
                    f.delay_ms = normalize_delay_ms(f.delay_ms);
                    f
                })
                .collect());
        }
    }
    decode_static_image_bytes(bytes)
}

fn decode_webp_asset(bytes: &[u8]) -> Result<Vec<AnimationFrame>> {
    match image::codecs::webp::WebPDecoder::new(Cursor::new(bytes)) {
        Ok(decoder) => {
            if decoder.has_animation() {
                if let Ok(frames) = collect_image_decoder_frames(decoder, "WebP") {
                    return Ok(frames);
                }
                // Fallback to libwebp animation decoder if image::codecs::webp fails on a variant.
                let frames = decode_webp_bytes(bytes)?;
                if !frames.is_empty() {
                    return Ok(frames
                        .into_iter()
                        .map(|mut f| {
                            f.delay_ms = normalize_delay_ms(f.delay_ms);
                            f
                        })
                        .collect());
                }
            } else {
                let img = DynamicImage::from_decoder(decoder)
                    .context("failed to decode static WebP")?
                    .to_rgba8();
                return single_frame_from_rgba(img, 100);
            }
        }
        Err(err) => {
            if let Ok(frames) = decode_webp_bytes(bytes) {
                if !frames.is_empty() {
                    return Ok(frames);
                }
            }
            return Err(anyhow!("invalid WebP: {err}"));
        }
    }
    decode_static_image_bytes(bytes)
}

fn decode_static_image_bytes(bytes: &[u8]) -> Result<Vec<AnimationFrame>> {
    let img = image::load_from_memory(bytes)
        .context("failed to decode image")?
        .to_rgba8();
    single_frame_from_rgba(img, 33)
}

fn single_frame_from_rgba(img: RgbaImage, delay_ms: u32) -> Result<Vec<AnimationFrame>> {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE {
        bail!("unsupported image dimensions {w}x{h}");
    }
    let (out_w, out_h, out_rgba) = if w > AUTO_DOWNSCALE_MAX_SIDE || h > AUTO_DOWNSCALE_MAX_SIDE {
        downscale_rgba_max_side(img.into_raw(), w, h, AUTO_DOWNSCALE_MAX_SIDE)
    } else {
        (w, h, img.into_raw())
    };
    Ok(vec![AnimationFrame {
        w: out_w,
        h: out_h,
        rgba: out_rgba,
        delay_ms,
    }])
}

// ---------------------------------------------------------------------------
// MOF (Motion Object Format) safe container / manifest parser
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct MofManifest {
    #[serde(default)]
    fps: Option<f32>,
    #[serde(default)]
    delay_ms: Option<u32>,
    #[serde(default)]
    frame_time_ms: Option<u32>,
    #[serde(default)]
    frames: Vec<MofFrameEntry>,
    #[serde(default, alias = "sprite_sheet")]
    atlas: Option<MofAtlasConfig>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum MofFrameEntry {
    Path(String),
    Detailed {
        #[serde(alias = "file", alias = "src", alias = "image")]
        path: String,
        #[serde(default, alias = "duration_ms", alias = "delay")]
        delay_ms: Option<u32>,
    },
}

#[derive(Debug, Deserialize)]
struct MofAtlasConfig {
    #[serde(alias = "file", alias = "src", alias = "path")]
    image: String,
    #[serde(alias = "columns")]
    cols: u32,
    rows: u32,
    #[serde(default, alias = "count")]
    frame_count: Option<usize>,
    #[serde(default)]
    fps: Option<f32>,
    #[serde(default, alias = "frame_time_ms")]
    delay_ms: Option<u32>,
}

fn sanitize_archive_entry_path(raw: &str) -> Result<String> {
    let normalized = raw.replace('\\', "/");
    let path = Path::new(&normalized);
    let mut parts = Vec::new();
    for comp in path.components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg
                    .to_str()
                    .ok_or_else(|| anyhow!("non-UTF8 archive path"))?;
                if s.is_empty() || s.contains('\0') {
                    bail!("invalid archive path segment");
                }
                parts.push(s);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("unsafe archive path '{raw}'");
            }
        }
    }
    if parts.is_empty() {
        bail!("empty archive path");
    }
    Ok(parts.join("/"))
}

fn decode_mof_bytes(bytes: &[u8], base_dir: Option<&Path>) -> Result<Vec<AnimationFrame>> {
    if is_png_magic(bytes) {
        return decode_apng_or_static_png(bytes);
    }
    if is_webp_magic(bytes) {
        return decode_webp_asset(bytes);
    }
    if is_gif_magic(bytes) {
        return decode_gif_bytes(bytes);
    }
    if is_zip_magic(bytes) {
        let entries = read_mof_zip_entries(bytes)?;
        return assemble_mof_from_entries(entries);
    }
    if is_tar_archive(bytes) {
        let entries = read_mof_tar_entries(bytes)?;
        return assemble_mof_from_entries(entries);
    }

    let trimmed = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map(|i| &bytes[i..])
        .unwrap_or(&[]);
    if trimmed.starts_with(b"{") {
        let manifest: MofManifest =
            serde_json::from_slice(trimmed).context("invalid .mof JSON manifest")?;
        return assemble_mof_from_disk_manifest(&manifest, base_dir);
    }

    bail!("unrecognized .mof container header")
}

fn read_mof_zip_entries(bytes: &[u8]) -> Result<HashMap<String, Vec<u8>>> {
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).context("invalid .mof ZIP")?;
    if archive.len() > MAX_MOF_ENTRIES {
        bail!(
            ".mof ZIP has {} entries, exceeding limit {MAX_MOF_ENTRIES}",
            archive.len()
        );
    }

    let mut entries = HashMap::new();
    let mut total_read = 0u64;
    for i in 0..archive.len() {
        let file = archive.by_index(i).context("corrupt .mof ZIP entry")?;
        if file.is_dir() {
            continue;
        }
        let enclosed = file
            .enclosed_name()
            .ok_or_else(|| anyhow!("unsafe .mof ZIP entry path (zip-slip rejected)"))?;
        let clean = sanitize_archive_entry_path(&enclosed.to_string_lossy())?;
        if file.size() > MAX_MOF_ENTRY_BYTES {
            bail!(
                ".mof entry '{clean}' exceeds per-entry limit ({} > {MAX_MOF_ENTRY_BYTES})",
                file.size()
            );
        }

        let mut buf = Vec::new();
        let read_limit = MAX_MOF_ENTRY_BYTES + 1;
        file.take(read_limit)
            .read_to_end(&mut buf)
            .with_context(|| format!("failed reading .mof entry '{clean}'"))?;
        if buf.len() as u64 > MAX_MOF_ENTRY_BYTES {
            bail!(".mof entry '{clean}' exceeded {MAX_MOF_ENTRY_BYTES}-byte limit");
        }
        total_read = total_read
            .checked_add(buf.len() as u64)
            .context(".mof total uncompressed size overflow")?;
        if total_read > MAX_MOF_TOTAL_BYTES {
            bail!(".mof archive exceeds {MAX_MOF_TOTAL_BYTES}-byte total limit");
        }
        entries.insert(clean, buf);
    }
    Ok(entries)
}

fn read_mof_tar_entries(bytes: &[u8]) -> Result<HashMap<String, Vec<u8>>> {
    let mut entries = HashMap::new();
    let mut pos = 0usize;
    let mut total_read = 0u64;
    let mut count = 0usize;

    while pos + 512 <= bytes.len() {
        let header = &bytes[pos..pos + 512];
        pos += 512;
        if header.iter().all(|&b| b == 0) {
            break;
        }
        count += 1;
        if count > MAX_MOF_ENTRIES {
            bail!(".mof TAR exceeds entry limit {MAX_MOF_ENTRIES}");
        }

        let name_end = header[..100].iter().position(|&b| b == 0).unwrap_or(100);
        let name = std::str::from_utf8(&header[..name_end]).context("non-UTF8 TAR entry name")?;
        let prefix_end = header[345..500]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(155);
        let prefix = std::str::from_utf8(&header[345..345 + prefix_end]).unwrap_or("");
        let full_name = if prefix.is_empty() {
            name.to_string()
        } else {
            format!("{prefix}/{name}")
        };

        let size_str = std::str::from_utf8(&header[124..136])
            .context("invalid TAR size field")?
            .trim_matches(|c: char| c == '\0' || c == ' ');
        let size = if size_str.is_empty() {
            0u64
        } else {
            u64::from_str_radix(size_str, 8).context("invalid octal TAR entry size")?
        };
        if size > MAX_MOF_ENTRY_BYTES {
            bail!(".mof TAR entry '{full_name}' exceeds {MAX_MOF_ENTRY_BYTES}-byte limit");
        }

        let type_flag = header[156];
        let padded = ((size as usize).checked_add(511).context("TAR size overflow")?) & !511;
        if pos + padded > bytes.len() {
            bail!("truncated .mof TAR entry '{full_name}'");
        }

        if type_flag == b'0' || type_flag == 0 {
            let clean = sanitize_archive_entry_path(&full_name)?;
            total_read = total_read
                .checked_add(size)
                .context(".mof TAR total size overflow")?;
            if total_read > MAX_MOF_TOTAL_BYTES {
                bail!(".mof TAR exceeds {MAX_MOF_TOTAL_BYTES}-byte total limit");
            }
            entries.insert(clean, bytes[pos..pos + size as usize].to_vec());
        }
        pos += padded;
    }

    Ok(entries)
}

fn manifest_default_delay_ms(
    delay_ms: Option<u32>,
    frame_time_ms: Option<u32>,
    fps: Option<f32>,
) -> u32 {
    let raw = delay_ms
        .or(frame_time_ms)
        .or_else(|| {
            fps.filter(|f| *f > 0.0 && f.is_finite())
                .map(|f| (1000.0 / f).round() as u32)
        })
        .unwrap_or(100);
    normalize_delay_ms(raw)
}

fn is_image_entry_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".png")
        || lower.ends_with(".apng")
        || lower.ends_with(".webp")
        || lower.ends_with(".gif")
        || lower.ends_with(".jpg")
        || lower.ends_with(".jpeg")
}

fn assemble_mof_from_entries(entries: HashMap<String, Vec<u8>>) -> Result<Vec<AnimationFrame>> {
    let manifest_key = ["mof.json", "manifest.json", "animation.json", "meta.json"]
        .into_iter()
        .find_map(|candidate| {
            entries
                .keys()
                .find(|k| *k == candidate || k.ends_with(&format!("/{candidate}")))
                .cloned()
        });

    if let Some(key) = manifest_key {
        let manifest: MofManifest = serde_json::from_slice(&entries[&key])
            .with_context(|| format!("invalid .mof manifest '{key}'"))?;
        let default_delay = manifest_default_delay_ms(
            manifest.delay_ms,
            manifest.frame_time_ms,
            manifest.fps,
        );

        if let Some(atlas) = &manifest.atlas {
            let clean = sanitize_archive_entry_path(&atlas.image)?;
            let img_bytes = entries
                .get(&clean)
                .ok_or_else(|| anyhow!(".mof atlas image '{clean}' not found in archive"))?;
            let rgba = image::load_from_memory(img_bytes)
                .with_context(|| format!("failed to decode .mof atlas '{clean}'"))?
                .to_rgba8();
            let delay_ms = manifest_default_delay_ms(atlas.delay_ms, None, atlas.fps);
            let frames = slice_sprite_sheet(
                rgba,
                atlas.cols,
                atlas.rows,
                atlas.frame_count,
                Duration::from_millis(delay_ms as u64),
            );
            if frames.is_empty() {
                bail!(".mof atlas '{clean}' produced zero frames");
            }
            return Ok(frames);
        }

        if !manifest.frames.is_empty() {
            if manifest.frames.len() > MAX_ANIM_FRAMES {
                bail!(".mof manifest exceeds {MAX_ANIM_FRAMES} frames");
            }
            let mut out = Vec::new();
            for entry in &manifest.frames {
                let (raw_path, entry_delay) = match entry {
                    MofFrameEntry::Path(p) => (p.as_str(), None),
                    MofFrameEntry::Detailed { path, delay_ms } => (path.as_str(), *delay_ms),
                };
                let clean = sanitize_archive_entry_path(raw_path)?;
                let data = entries
                    .get(&clean)
                    .ok_or_else(|| anyhow!(".mof frame '{clean}' not found in archive"))?;
                let mut decoded = decode_animation_asset(data, Some(&clean))?;
                if let Some(ms) = entry_delay {
                    let norm = normalize_delay_ms(ms);
                    for f in &mut decoded {
                        f.delay_ms = norm;
                    }
                } else if decoded.len() == 1 {
                    decoded[0].delay_ms = default_delay;
                }
                out.extend(decoded);
                if out.len() > MAX_ANIM_FRAMES {
                    bail!(".mof decoded frames exceed {MAX_ANIM_FRAMES}");
                }
            }
            return Ok(out);
        }
    }

    let mut image_keys: Vec<String> = entries
        .keys()
        .filter(|k| is_image_entry_name(k))
        .cloned()
        .collect();
    image_keys.sort();
    if image_keys.is_empty() {
        bail!(".mof archive contains no image frames or manifest");
    }
    if image_keys.len() > MAX_ANIM_FRAMES {
        bail!(".mof archive exceeds {MAX_ANIM_FRAMES} image entries");
    }

    let mut out = Vec::new();
    for key in image_keys {
        let mut decoded = decode_animation_asset(&entries[&key], Some(&key))?;
        if decoded.len() == 1 {
            decoded[0].delay_ms = 100;
        }
        out.extend(decoded);
        if out.len() > MAX_ANIM_FRAMES {
            bail!(".mof decoded frames exceed {MAX_ANIM_FRAMES}");
        }
    }
    Ok(out)
}

fn resolve_safe_disk_child(base_dir: &Path, rel: &str) -> Result<PathBuf> {
    let clean = sanitize_archive_entry_path(rel)?;
    let canon_root = std::fs::canonicalize(base_dir)
        .with_context(|| format!("canonicalize {}", base_dir.display()))?;
    let candidate = canon_root.join(&clean);
    let canon_target = std::fs::canonicalize(&candidate)
        .with_context(|| format!("missing .mof referenced file '{}'", candidate.display()))?;
    if !canon_target.starts_with(&canon_root) {
        bail!("path traversal rejected for '{rel}'");
    }
    Ok(canon_target)
}

fn assemble_mof_from_disk_manifest(
    manifest: &MofManifest,
    base_dir: Option<&Path>,
) -> Result<Vec<AnimationFrame>> {
    let base = base_dir.ok_or_else(|| {
        anyhow!(".mof JSON manifest with external paths requires a filesystem directory")
    })?;
    let default_delay = manifest_default_delay_ms(
        manifest.delay_ms,
        manifest.frame_time_ms,
        manifest.fps,
    );

    if let Some(atlas) = &manifest.atlas {
        let path = resolve_safe_disk_child(base, &atlas.image)?;
        let img_bytes = std::fs::read(&path)?;
        let rgba = image::load_from_memory(&img_bytes)?.to_rgba8();
        let delay_ms = manifest_default_delay_ms(atlas.delay_ms, None, atlas.fps);
        let frames = slice_sprite_sheet(
            rgba,
            atlas.cols,
            atlas.rows,
            atlas.frame_count,
            Duration::from_millis(delay_ms as u64),
        );
        if frames.is_empty() {
            bail!(".mof atlas '{}' produced zero frames", path.display());
        }
        return Ok(frames);
    }

    if manifest.frames.is_empty() {
        bail!(".mof JSON manifest has no frames or atlas");
    }
    if manifest.frames.len() > MAX_ANIM_FRAMES {
        bail!(".mof manifest exceeds {MAX_ANIM_FRAMES} frames");
    }

    let mut out = Vec::new();
    for entry in &manifest.frames {
        let (raw_path, entry_delay) = match entry {
            MofFrameEntry::Path(p) => (p.as_str(), None),
            MofFrameEntry::Detailed { path, delay_ms } => (path.as_str(), *delay_ms),
        };
        let path = resolve_safe_disk_child(base, raw_path)?;
        let mut decoded = decode_animation_asset_from_path(&path)?;
        if let Some(ms) = entry_delay {
            let norm = normalize_delay_ms(ms);
            for f in &mut decoded {
                f.delay_ms = norm;
            }
        } else if decoded.len() == 1 {
            decoded[0].delay_ms = default_delay;
        }
        out.extend(decoded);
        if out.len() > MAX_ANIM_FRAMES {
            bail!(".mof decoded frames exceed {MAX_ANIM_FRAMES}");
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    fn encode_png_bytes(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, w, h);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(rgba).unwrap();
        writer.finish().unwrap();
        out
    }

    #[test]
    fn slice_sprite_sheet_2x2_with_3_active_frames() {
        let mut img = RgbaImage::new(4, 4);
        let colors = [
            [255, 0, 0, 255],   // (0,0) top-left
            [0, 255, 0, 255],   // (1,0) top-right
            [0, 0, 255, 255],   // (0,1) bottom-left
            [255, 255, 0, 255], // (1,1) bottom-right (unused)
        ];
        for (cell_idx, color) in colors.iter().enumerate() {
            let cx = ((cell_idx as u32) % 2) * 2;
            let cy = ((cell_idx as u32) / 2) * 2;
            for dy in 0..2 {
                for dx in 0..2 {
                    img.put_pixel(cx + dx, cy + dy, image::Rgba(*color));
                }
            }
        }

        let frames = slice_sprite_sheet(img, 2, 2, Some(3), Duration::from_millis(80));
        assert_eq!(frames.len(), 3);
        for (i, frame) in frames.iter().enumerate() {
            assert_eq!(frame.w, 2);
            assert_eq!(frame.h, 2);
            assert_eq!(frame.delay_ms, 80);
            assert_eq!(&frame.rgba[..4], &colors[i]);
        }
    }

    #[test]
    fn decode_animation_asset_dispatches_gif() {
        let mut gif_bytes = Vec::new();
        {
            let mut enc = image::codecs::gif::GifEncoder::new(&mut gif_bytes);
            let f1 = image::Frame::from_parts(
                RgbaImage::from_pixel(2, 2, image::Rgba([255, 0, 0, 255])),
                0,
                0,
                image::Delay::from_numer_denom_ms(60, 1),
            );
            let f2 = image::Frame::from_parts(
                RgbaImage::from_pixel(2, 2, image::Rgba([0, 255, 0, 255])),
                0,
                0,
                image::Delay::from_numer_denom_ms(120, 1),
            );
            enc.encode_frames([f1, f2]).unwrap();
        }

        let frames = decode_animation_asset(&gif_bytes, Some("test.gif")).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].w, 2);
        assert_eq!(frames[0].delay_ms, 60);
        assert_eq!(frames[1].delay_ms, 120);
    }

    #[test]
    fn decode_animation_asset_dispatches_apng_and_static_png() {
        let mut apng = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut apng, 2, 2);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_animated(2, 0).unwrap();
            let mut writer = encoder.write_header().unwrap();
            writer.set_frame_delay(50, 1000).unwrap();
            writer.write_image_data(&[255, 0, 0, 255].repeat(4)).unwrap();
            writer.set_frame_delay(90, 1000).unwrap();
            writer.write_image_data(&[0, 255, 0, 255].repeat(4)).unwrap();
            writer.finish().unwrap();
        }
        let anim_frames = decode_animation_asset(&apng, Some("anim.apng")).unwrap();
        assert_eq!(anim_frames.len(), 2);
        assert_eq!(anim_frames[0].delay_ms, 50);
        assert_eq!(anim_frames[1].delay_ms, 90);

        let static_png = encode_png_bytes(2, 2, &[10, 20, 30, 255].repeat(4));
        let static_frames = decode_animation_asset(&static_png, Some("static.png")).unwrap();
        assert_eq!(static_frames.len(), 1);
        assert_eq!(static_frames[0].w, 2);
    }

    #[test]
    fn decode_animation_asset_dispatches_webp_static_and_animated() {
        // Static WebP fallback
        let mut static_webp = Vec::new();
        {
            let img = RgbaImage::from_pixel(2, 2, image::Rgba([12, 34, 56, 255]));
            let enc = image::codecs::webp::WebPEncoder::new_lossless(&mut static_webp);
            enc.encode(img.as_raw(), 2, 2, image::ExtendedColorType::Rgba8)
                .unwrap();
        }
        let static_frames = decode_animation_asset(&static_webp, Some("static.webp")).unwrap();
        assert_eq!(static_frames.len(), 1);
        assert_eq!(static_frames[0].w, 2);

        // Animated WebP
        let anim_in = vec![
            AnimationFrame {
                w: 2,
                h: 2,
                rgba: [255, 0, 0, 255].repeat(4),
                delay_ms: 40,
            },
            AnimationFrame {
                w: 2,
                h: 2,
                rgba: [0, 0, 255, 255].repeat(4),
                delay_ms: 80,
            },
        ];
        let anim_webp = crate::pipeline::encode_animated_webp(&anim_in, 90.0).unwrap();
        let decoded = decode_animation_asset(&anim_webp, Some("anim.webp")).unwrap();
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].w, 2);
    }

    #[test]
    fn decode_animation_asset_mof_zip_and_zip_slip_rejected() {
        let f1 = encode_png_bytes(2, 2, &[255, 0, 0, 255].repeat(4));
        let f2 = encode_png_bytes(2, 2, &[0, 255, 0, 255].repeat(4));
        let manifest = r#"{"frames":[{"path":"frames/01.png","delay_ms":45},{"path":"frames/02.png","delay_ms":75}]}"#;

        let mut zip_buf = Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut zip_buf);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("mof.json", opts).unwrap();
            zw.write_all(manifest.as_bytes()).unwrap();
            zw.start_file("frames/01.png", opts).unwrap();
            zw.write_all(&f1).unwrap();
            zw.start_file("frames/02.png", opts).unwrap();
            zw.write_all(&f2).unwrap();
            zw.finish().unwrap();
        }
        let frames = decode_animation_asset(&zip_buf.into_inner(), Some("pet.mof")).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].delay_ms, 45);
        assert_eq!(frames[1].delay_ms, 75);

        // Zip-slip entry must be rejected
        let mut bad_zip = Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut bad_zip);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("../evil.png", opts).unwrap();
            zw.write_all(&f1).unwrap();
            zw.finish().unwrap();
        }
        assert!(decode_animation_asset(&bad_zip.into_inner(), Some("bad.mof")).is_err());

        // MOF wrapping APNG bytes directly
        let mut apng = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut apng, 2, 2);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_animated(2, 0).unwrap();
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(&[255, 0, 0, 255].repeat(4)).unwrap();
            writer.write_image_data(&[0, 255, 0, 255].repeat(4)).unwrap();
            writer.finish().unwrap();
        }
        let wrapped = decode_animation_asset(&apng, Some("wrapped.mof")).unwrap();
        assert_eq!(wrapped.len(), 2);
    }

    #[test]
    fn decode_animation_asset_mof_tar_archive() {
        let f1 = encode_png_bytes(2, 2, &[255, 0, 0, 255].repeat(4));
        let mut tar = Vec::new();
        let mut header = [0u8; 512];
        let name = b"01.png";
        header[..name.len()].copy_from_slice(name);
        let size_str = format!("{:011o}\0", f1.len());
        header[124..136].copy_from_slice(size_str.as_bytes());
        header[156] = b'0';
        header[257..262].copy_from_slice(b"ustar");
        for b in &mut header[148..156] {
            *b = b' ';
        }
        let sum: u32 = header.iter().map(|&b| b as u32).sum();
        let cksum = format!("{sum:06o}\0 ");
        header[148..156].copy_from_slice(cksum.as_bytes());
        tar.extend_from_slice(&header);
        tar.extend_from_slice(&f1);
        let pad = (512 - (f1.len() % 512)) % 512;
        tar.extend(std::iter::repeat_n(0u8, pad));
        tar.extend(std::iter::repeat_n(0u8, 1024));

        let frames = decode_animation_asset(&tar, Some("pack.mof")).unwrap();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].w, 2);
    }
}
