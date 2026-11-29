//! Reader for AnimaEngine `.mdaa` packs.
//!
//! A `.mdaa` file is a plain ZIP archive with the following layout (see
//! `decompiled/main/mdaa_io.py`):
//!
//! ```text
//! pack.json                 # Pack dataclass: regions, event clip, matcher cfg, tracks
//! meta.json                 # editor state: speed multipliers + confirm_cfg
//! frames/regionN.npz        # captured frames, npz member "frames" -> (T,H,W,3) uint8
//! assets/<file>             # animation assets (gif/png/webp/apng) referenced by tracks
//! ```
//!
//! The loader accepts any plain ZIP (not just the `.mdaa` extension) and also an
//! unpacked pack directory.  Archives zipped from a folder (`my-pack/pack.json`)
//! are handled transparently: the shallowest `pack.json` wins and all paths are
//! resolved relative to it.
//!
//! An optional *assets source* (second ZIP or directory) can be supplied for
//! packs whose `asset_path`s point at files that no longer exist — common with
//! packs made on Windows (`C:\Users\...\hero.gif`).  Assets are resolved from
//! the pack first, then from the extra source, matching nested directories by
//! path suffix and finally by file name.
//!
//! Nothing is extracted to disk: the whole archive is parsed in memory, which is
//! both faster and safer than the reference implementation's `tempfile.mkdtemp`.
//!
//! Real-world packs are messy (missing meta, absolute Windows asset paths, empty
//! regions), so the loader is deliberately tolerant and reports problems as
//! warnings instead of failing the whole load.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use zip::ZipArchive;

use crate::npy::{parse_npy, MAX_NPY_ELEMENTS};

// ---------------------------------------------------------------------------
// Hard limits for untrusted packs
// ---------------------------------------------------------------------------

/// A single archive member may not declare/unpack more than this.
pub const MAX_ENTRY_BYTES: u64 = 1024 * 1024 * 1024;
/// Total bytes a loader may read from one pack (including repeated reads).
pub const MAX_TOTAL_UNPACKED_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Refuse archives with an absurd number of entries.
pub const MAX_ARCHIVE_ENTRIES: usize = 100_000;
/// Largest accepted image/animation frame dimension.
pub const MAX_IMAGE_SIDE: u32 = 8192;
/// Decoder allocation cap for a single static image.
pub const MAX_IMAGE_ALLOC_BYTES: u64 = 256 * 1024 * 1024;
/// Largest number of frames decoded from one animation.
pub const MAX_ANIMATION_FRAMES: usize = 4096;
/// Total RGBA bytes decoded from one animation.
pub const MAX_ANIMATION_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Smart downscale cap for playback frames in foxbat (longest side in pixels).
pub const FOXBAT_MAX_FRAME_SIDE: u32 = 768;
/// Largest number of cells a sprite sheet may produce.
pub const MAX_SPRITE_FRAMES: u32 = 4096;
/// Largest file read from disk next to a pack.
pub const MAX_DISK_ASSET_BYTES: u64 = MAX_ENTRY_BYTES;

/// Normalize a user-/pack-supplied relative path to a safe `/`-separated form.
///
/// Rejects absolute paths, drive letters / NTFS streams (any `:`), UNC paths,
/// `..` traversal, URL schemes, NUL/control characters and empty names.
pub fn sanitize_relative_path(rel_path: &str) -> Result<String> {
    if rel_path.trim().is_empty() {
        bail!("path is empty");
    }
    if rel_path.contains('\0') {
        bail!("path contains a NUL byte");
    }
    if rel_path.chars().any(|c| c.is_control()) {
        bail!("path contains control characters");
    }

    let lower = rel_path.to_ascii_lowercase();
    if lower.contains("://")
        || lower.starts_with("file:")
        || lower.starts_with("http:")
        || lower.starts_with("https:")
        || lower.starts_with("ftp:")
        || lower.starts_with("data:")
    {
        bail!("URLs are not valid asset paths");
    }

    let normalized = rel_path.replace('\\', "/");
    if normalized.starts_with('/') {
        bail!("absolute paths are not allowed");
    }

    let mut parts = Vec::new();
    for part in normalized.split('/') {
        match part {
            "" | "." => continue,
            ".." => bail!("parent-directory traversal is not allowed"),
            _ => {
                if part.contains(':') {
                    bail!("drive letters / alternate data streams are not allowed");
                }
                parts.push(part);
            }
        }
    }
    if parts.is_empty() {
        bail!("path does not name a file");
    }
    Ok(parts.join("/"))
}

/// Resolve `rel_path` under `pack_root`, refusing anything that escapes it.
///
/// This is the single containment check used for files on disk (unpacked
/// packs, assets supplied next to a `.mdaa`, sprite sidecars).  It validates
/// the path lexically first and then uses `canonicalize` so symlinks cannot
/// point outside the root either.  Nonexistent leaf paths are supported: the
/// nearest existing ancestor is canonicalized and checked instead.
pub fn resolve_safe_asset_path(pack_root: &Path, rel_path: &str) -> Result<PathBuf> {
    let rel = sanitize_relative_path(rel_path)
        .with_context(|| format!("unsafe asset path {rel_path:?}"))?;
    let root = pack_root
        .canonicalize()
        .with_context(|| format!("cannot resolve pack root {}", pack_root.display()))?;
    let candidate = root.join(&rel);

    let resolved = match candidate.canonicalize() {
        Ok(path) => path,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            canonicalize_existing_ancestor(&candidate)?
        }
        Err(err) => {
            return Err(err)
                .with_context(|| format!("cannot resolve asset {}", candidate.display()))
        }
    };
    if !resolved.starts_with(&root) {
        bail!(
            "asset path {rel_path:?} resolves outside the pack root {}",
            root.display()
        );
    }
    Ok(candidate)
}

fn canonicalize_existing_ancestor(path: &Path) -> Result<PathBuf> {
    let mut current = path.to_path_buf();
    loop {
        match current.canonicalize() {
            Ok(resolved) => return Ok(resolved),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                if !current.pop() {
                    return Err(err).with_context(|| {
                        format!("cannot resolve any parent of {}", path.display())
                    });
                }
            }
            Err(err) => {
                return Err(err).with_context(|| format!("cannot resolve {}", current.display()))
            }
        }
    }
}

fn read_file_limited(path: &Path) -> Result<Vec<u8>> {
    let meta =
        std::fs::metadata(path).with_context(|| format!("cannot stat asset {}", path.display()))?;
    if !meta.is_file() {
        bail!("asset is not a regular file: {}", path.display());
    }
    if meta.len() > MAX_DISK_ASSET_BYTES {
        bail!(
            "asset {} is too large ({} bytes, limit {MAX_DISK_ASSET_BYTES})",
            path.display(),
            meta.len()
        );
    }
    let mut file =
        File::open(path).with_context(|| format!("cannot open asset {}", path.display()))?;
    let mut out = Vec::with_capacity(meta.len() as usize);
    std::io::Read::by_ref(&mut file)
        .take(MAX_DISK_ASSET_BYTES + 1)
        .read_to_end(&mut out)
        .with_context(|| format!("cannot read asset {}", path.display()))?;
    if out.len() as u64 > MAX_DISK_ASSET_BYTES {
        bail!(
            "asset {} grew beyond the {MAX_DISK_ASSET_BYTES}-byte limit",
            path.display()
        );
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// pack.json model (mirrors decompiled/main/models.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Region {
    pub id: String,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub kind: String,
    pub points: Option<Value>,
    pub name: String,
}

impl Default for Region {
    fn default() -> Self {
        Self {
            id: String::new(),
            x: 0.0,
            y: 0.0,
            w: 0.0,
            h: 0.0,
            kind: "rect".to_string(),
            points: None,
            name: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EventClip {
    pub id: String,
    pub name: String,
    pub fps: f64,
    pub frame_count: i64,
    pub start_index: i64,
    pub end_index: Option<i64>,
}

impl Default for EventClip {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            fps: 30.0,
            frame_count: 0,
            start_index: 0,
            end_index: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MatchSettings {
    pub mode: String,
    pub threshold: f64,
    pub agg: String,
    #[serde(default)]
    pub region_weights: HashMap<String, f64>,
    pub cooldown_ms: i64,
    pub start_frames_to_check: i64,
    pub stop_on_mismatch: bool,
    pub stop_grace_ms: i64,
    pub cooldown_from: String,
    pub ref_mode: String,
    pub ref_frame_index: i64,
    pub seq_len: i64,
    pub seq_step: i64,
}

impl Default for MatchSettings {
    fn default() -> Self {
        Self {
            mode: "ORB_HASH".to_string(),
            threshold: 0.75,
            agg: "mean".to_string(),
            region_weights: HashMap::new(),
            cooldown_ms: 500,
            start_frames_to_check: 3,
            stop_on_mismatch: true,
            stop_grace_ms: 250,
            cooldown_from: "activate".to_string(),
            ref_mode: "anchor".to_string(),
            ref_frame_index: 0,
            seq_len: 8,
            seq_step: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Action {
    pub t_ms: i64,
    pub kind: String,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub dur_ms: i64,
    pub move_mode: String,
    /// The editor writes sound paths into `path` (and older builds into
    /// `sound_path`); both are accepted.
    pub path: Option<String>,
    pub sound_path: Option<String>,
    pub volume: f64,
}

impl Default for Action {
    fn default() -> Self {
        Self {
            t_ms: 0,
            kind: String::new(),
            x: None,
            y: None,
            dur_ms: 0,
            move_mode: "smooth".to_string(),
            path: None,
            sound_path: None,
            volume: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InteractionKind {
    ClickLeft,
    ClickRight,
    HoverEnter,
    HoverLeave,
    DragStart,
    DragEnd,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct InteractionTrigger {
    pub event: Option<InteractionKind>,
    pub sound_path: Option<String>,
    pub volume: f64,
    pub target_track: Option<String>,
    pub duration_ms: Option<i64>,
    pub next_state: Option<String>,
}

impl Default for InteractionTrigger {
    fn default() -> Self {
        Self {
            event: None,
            sound_path: None,
            volume: 1.0,
            target_track: None,
            duration_ms: None,
            next_state: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default)]
pub struct ChromaKeyCfg {
    pub enabled: bool,
    pub color: [f32; 3],
    pub similarity: f32,
    pub smoothness: f32,
    pub despill: f32,
}

impl Default for ChromaKeyCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            color: [0.0, 1.0, 0.0],
            similarity: 0.25,
            smoothness: 0.12,
            despill: 0.65,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AnimTrack {
    pub id: String,
    pub name: String,
    pub asset_path: String,
    pub start_visible: bool,
    pub actions: Vec<Action>,
    /// Optional sprite-sheet layout for image assets.  Packs made by the
    /// original editor leave this empty (it stores pre-cut animations), but the
    /// field lets sprite sheets be used directly and mirrors the keys of
    /// `sprite_config.json` from AnimaEngine's sprite editor.
    pub sprite: Option<SpriteSheet>,
    /// Enables pointer hit-testing and input triggers for this track.
    pub interactive: bool,
    /// Allows dragging this track across the screen.
    pub draggable: bool,
    /// Interactive state/sound triggers (`on_click_left`, `hover_enter`, ...).
    pub triggers: Vec<InteractionTrigger>,
    /// Optional real-time GPU chroma-key + despill configuration.
    pub chroma_key: Option<ChromaKeyCfg>,
}

impl Default for AnimTrack {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            asset_path: String::new(),
            start_visible: true,
            actions: Vec::new(),
            sprite: None,
            interactive: false,
            draggable: false,
            triggers: Vec::new(),
            chroma_key: None,
        }
    }
}

/// Layout of a sprite sheet image (`frame_width` × `frame_height` cells,
/// optional padding/spacing, row-major order).
///
/// All keys accept the names used by AnimaEngine's `sprite_config.json`
/// (`sheet_padding_left`, `sheet_spacing_horizontal`, `frame_count`,
/// `frame_time`, `start_frame`, …) as aliases.  `start_frame` is 1-based, like
/// the original sprite editor.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SpriteSheet {
    #[serde(alias = "frame_w")]
    pub frame_width: u32,
    #[serde(alias = "frame_h")]
    pub frame_height: u32,
    pub columns: Option<u32>,
    pub rows: Option<u32>,
    #[serde(alias = "frame_count")]
    pub count: Option<u32>,
    #[serde(alias = "frame_time", alias = "delay_ms", alias = "frame_delay_ms")]
    pub frame_time_ms: Option<u32>,
    pub fps: Option<f64>,
    #[serde(alias = "sheet_padding_left")]
    pub padding_left: u32,
    #[serde(alias = "sheet_padding_top")]
    pub padding_top: u32,
    #[serde(alias = "sheet_spacing_horizontal")]
    pub spacing_x: u32,
    #[serde(alias = "sheet_spacing_vertical")]
    pub spacing_y: u32,
    /// 1-based index of the first cell to play (the sprite editor's default).
    pub start_frame: u32,
}

impl Default for SpriteSheet {
    fn default() -> Self {
        Self {
            frame_width: 64,
            frame_height: 64,
            columns: None,
            rows: None,
            count: None,
            frame_time_ms: None,
            fps: None,
            padding_left: 0,
            padding_top: 0,
            spacing_x: 0,
            spacing_y: 0,
            start_frame: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Pack {
    pub id: String,
    pub name: String,
    pub created_ts: f64,
    pub regions: Vec<Region>,
    pub event: EventClip,
    #[serde(rename = "match")]
    pub match_cfg: MatchSettings,
    pub animations: Vec<AnimTrack>,
    pub action_speed: f64,
}

// ---------------------------------------------------------------------------
// meta.json model
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Meta {
    pub speed_mult: Option<f64>,
    pub anim_speed_mult: Option<f64>,
    pub confirm_cfg: Option<ConfirmCfg>,
}

/// Overrides written by the editor sidebar when the pack is exported.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ConfirmCfg {
    pub loop_delay_ms: Option<i64>,
    pub mode: Option<String>,
    pub threshold: Option<f64>,
    pub ref_mode: Option<String>,
    pub ref_frame_index: Option<i64>,
    pub seq_len: Option<i64>,
    pub seq_step: Option<i64>,
    pub cooldown_from: Option<String>,
    pub cooldown_ms: Option<i64>,
    pub start_frames_to_check: Option<i64>,
    pub stop_on_mismatch: Option<bool>,
    pub stop_grace_ms: Option<i64>,
    pub agg: Option<String>,
    pub region_weights: Option<HashMap<String, f64>>,
}

// ---------------------------------------------------------------------------
// Runtime matcher config (pack + meta overrides, as the editor applies them)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoreMode {
    /// aHash only.  This is what the reference runtime actually does for the
    /// default `ORB_HASH` string (see `mdaa_runner._apply_match_to_engine`).
    AHash,
    /// aHash + normalized cross-correlation.  Opt-in, much more robust on HUDs
    /// but not bit-for-bit identical to the reference runtime.
    Enhanced,
    /// Approximation of the `SIFT_LIB` mode.
    SiftLib,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefMode {
    Anchor,
    Sequencer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggMode {
    Mean,
    Min,
    Weighted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CooldownFrom {
    Activate,
    Deactivate,
}

#[derive(Debug, Clone)]
pub struct MatchCfg {
    pub mode: ScoreMode,
    pub threshold: f32,
    pub agg: AggMode,
    pub region_weights: HashMap<String, f32>,
    pub cooldown_ms: i64,
    pub start_frames: u32,
    pub stop_on_mismatch: bool,
    pub stop_grace_ms: i64,
    pub cooldown_from: CooldownFrom,
    pub ref_mode: RefMode,
    pub ref_frame_index: usize,
    pub seq_len: usize,
    pub seq_step: usize,
    pub loop_delay_ms: i64,
}

impl MatchCfg {
    pub fn from_pack(pack: &Pack, meta: &Meta) -> Self {
        let m = &pack.match_cfg;
        let c = meta.confirm_cfg.clone().unwrap_or_default();

        let mode_str = c.mode.clone().unwrap_or_else(|| m.mode.clone());
        let mode = score_mode_from_str(&mode_str);
        let agg_str = c.agg.clone().unwrap_or_else(|| m.agg.clone());

        Self {
            mode,
            threshold: c.threshold.unwrap_or(m.threshold).clamp(0.0, 1.0) as f32,
            agg: match agg_str.to_ascii_lowercase().as_str() {
                "min" => AggMode::Min,
                "weighted" => AggMode::Weighted,
                _ => AggMode::Mean,
            },
            region_weights: c
                .region_weights
                .clone()
                .unwrap_or_else(|| m.region_weights.clone())
                .into_iter()
                .map(|(k, v)| (k, v as f32))
                .collect(),
            cooldown_ms: c.cooldown_ms.unwrap_or(m.cooldown_ms).max(0),
            start_frames: c
                .start_frames_to_check
                .unwrap_or(m.start_frames_to_check)
                .max(1) as u32,
            stop_on_mismatch: c.stop_on_mismatch.unwrap_or(m.stop_on_mismatch),
            stop_grace_ms: c.stop_grace_ms.unwrap_or(m.stop_grace_ms).max(0),
            cooldown_from: match c
                .cooldown_from
                .as_deref()
                .unwrap_or(&m.cooldown_from)
                .to_ascii_lowercase()
                .as_str()
            {
                "deactivate" => CooldownFrom::Deactivate,
                _ => CooldownFrom::Activate,
            },
            ref_mode: match c
                .ref_mode
                .as_deref()
                .unwrap_or(&m.ref_mode)
                .to_ascii_lowercase()
                .as_str()
            {
                "sequencer" => RefMode::Sequencer,
                _ => RefMode::Anchor,
            },
            ref_frame_index: c.ref_frame_index.unwrap_or(m.ref_frame_index).max(0) as usize,
            seq_len: c.seq_len.unwrap_or(m.seq_len).max(1) as usize,
            seq_step: c.seq_step.unwrap_or(m.seq_step).max(1) as usize,
            loop_delay_ms: c.loop_delay_ms.unwrap_or(0).max(0),
        }
    }
}

/// The reference runtime maps the mode string as follows:
/// `sift*` -> SIFT, anything containing `hash` (including `ORB_HASH`) -> aHash,
/// anything containing `orb` -> ORB.  We keep the same mapping so packs behave
/// the same; the UI can upgrade aHash to `Enhanced` at runtime.
pub fn score_mode_from_str(raw: &str) -> ScoreMode {
    let s = raw.trim().to_ascii_lowercase();
    if s.contains("sift") {
        ScoreMode::SiftLib
    } else if s.contains("hash") {
        ScoreMode::AHash
    } else {
        // "orb" would need a real ORB implementation; use the aHash-compatible
        // path (the reference falls back to aHash when ORB has <8 features).
        ScoreMode::AHash
    }
}

// ---------------------------------------------------------------------------
// Decoded media
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct RgbFrame {
    pub w: usize,
    pub h: usize,
    /// Tightly packed RGB8.
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct Clip {
    pub frames: Vec<RgbFrame>,
}

#[derive(Debug, Clone)]
pub struct AssetFrame {
    pub w: u32,
    pub h: u32,
    /// LZ4-compressed tightly packed RGBA8 (`lz4_flex::block::compress`).
    pub lz4_compressed: Vec<u8>,
    pub delay_ms: u32,
}

impl AssetFrame {
    /// Compress an RGBA8 frame into RAM using LZ4.
    pub fn from_rgba(w: u32, h: u32, rgba: &[u8], delay_ms: u32) -> Self {
        Self {
            w,
            h,
            lz4_compressed: lz4_flex::block::compress(rgba),
            delay_ms,
        }
    }

    /// Downscale proportionally to `max_side` if larger, then compress with LZ4.
    pub fn from_rgba_downscaled(
        w: u32,
        h: u32,
        rgba: Vec<u8>,
        delay_ms: u32,
        max_side: u32,
    ) -> Self {
        let (out_w, out_h, out_rgba) = if w > max_side || h > max_side {
            anima_ai::downscale_rgba_max_side(rgba, w, h, max_side)
        } else {
            (w, h, rgba)
        };
        Self::from_rgba(out_w, out_h, &out_rgba, delay_ms)
    }

    /// Expected uncompressed RGBA8 byte length (`w * h * 4`).
    #[inline]
    pub fn expected_rgba_len(&self) -> usize {
        (self.w as usize)
            .saturating_mul(self.h as usize)
            .saturating_mul(4)
    }

    /// Decompress this frame's RGBA8 pixels into a reusable `dst` buffer.
    pub fn decompress_into(&self, dst: &mut Vec<u8>) -> Result<()> {
        let expected = self.expected_rgba_len();
        dst.resize(expected, 0);
        if expected == 0 {
            return Ok(());
        }
        let written = lz4_flex::block::decompress_into(&self.lz4_compressed, dst)
            .map_err(|e| anyhow::anyhow!("LZ4 frame decompression failed: {e}"))?;
        if written != expected {
            bail!(
                "LZ4 frame size mismatch: decoded {written} bytes, expected {expected} ({}x{})",
                self.w,
                self.h
            );
        }
        Ok(())
    }

    /// Decompress this frame into a newly allocated RGBA8 `Vec<u8>`.
    pub fn decompress_rgba(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.decompress_into(&mut out)?;
        Ok(out)
    }
}

#[derive(Debug, Clone)]
pub struct RawAsset {
    pub frames: Vec<AssetFrame>,
    pub source: String,
}

#[derive(Debug, Clone)]
pub struct RawPack {
    pub path: PathBuf,
    pub pack: Pack,
    pub meta: Meta,
    /// One clip per region index (missing/short regions are `None`).
    pub clips: Vec<Option<Clip>>,
    /// One decoded asset per `pack.animations` entry (`None` if unavailable).
    pub assets: Vec<Option<RawAsset>>,
    /// Audio files embedded in the archive, keyed by lower-case basename.
    pub embedded_sounds: HashMap<String, Vec<u8>>,
    pub warnings: Vec<String>,
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

pub fn load_mdaa(path: impl AsRef<Path>) -> Result<RawPack> {
    load_pack(path, None)
}

/// Load a pack from a ZIP archive (`.mdaa`, `.zip`, …) or an unpacked folder.
///
/// `extra_assets` optionally points at another archive or folder that supplies
/// animation assets the pack itself cannot resolve.  Assets come from the pack
/// first and from the extra source second; both are searched recursively by
/// relative path, then by file name.
pub fn load_pack(path: impl AsRef<Path>, extra_assets: Option<&Path>) -> Result<RawPack> {
    let path = path.as_ref().to_path_buf();
    if is_standalone_animation_path(&path) && path.is_file() {
        return load_standalone_animation_pack(path);
    }
    let mut pack_src = Source::open(&path)?;
    let names = pack_src.names.clone();
    let mut warnings = std::mem::take(&mut pack_src.warnings);

    let pack_candidates = names
        .iter()
        .filter(|n| n.as_str() == "pack.json" || n.ends_with("/pack.json"))
        .count();
    let pack_entry = find_pack_entry(&names).with_context(|| {
        format!(
            "{} does not contain pack.json{}",
            path.display(),
            if path.is_dir() {
                ""
            } else {
                " (it is not a .mdaa/.zip pack archive)"
            }
        )
    })?;
    if pack_candidates > 1 {
        warnings.push(format!(
            "multiple pack.json files found; using '{pack_entry}'"
        ));
    }
    let prefix = pack_entry
        .rfind('/')
        .map(|i| pack_entry[..=i].to_string())
        .unwrap_or_default();

    // Optional second source with animation assets / sounds.
    let mut extra_src = extra_assets.and_then(|extra| match Source::open(extra) {
        Ok(src) => {
            log::info!(
                "assets source: {} ({} file(s))",
                extra.display(),
                src.names.len()
            );
            Some(src)
        }
        Err(err) => {
            warnings.push(format!(
                "assets source {} ignored: {err:#}",
                extra.display()
            ));
            None
        }
    });
    if let Some(src) = extra_src.as_ref() {
        warnings.extend(src.warnings.iter().cloned());
    }

    let pack_bytes = pack_src.read(&pack_entry)?;
    let pack: Pack = match serde_json::from_slice(&pack_bytes) {
        Ok(p) => p,
        Err(err) => {
            // Some third-party tools wrap the pack in {"pack": {...}}.
            let value: Value = serde_json::from_slice(&pack_bytes)
                .with_context(|| format!("invalid pack.json: {err}"))?;
            let inner = value
                .get("pack")
                .cloned()
                .with_context(|| format!("invalid pack.json: {err}"))?;
            serde_json::from_value(inner).context("invalid pack.json (wrapped form)")?
        }
    };

    let meta_entry = format!("{prefix}meta.json");
    let meta = if names.iter().any(|n| n == &meta_entry) {
        let bytes = pack_src.read(&meta_entry)?;
        serde_json::from_slice(&bytes).unwrap_or_else(|e| {
            warnings.push(format!("meta.json ignored: {e}"));
            Meta::default()
        })
    } else {
        warnings.push("meta.json is missing; using pack.json defaults".to_string());
        Meta::default()
    };

    // --- frames -----------------------------------------------------------
    let mut clips: Vec<Option<Clip>> = vec![None; pack.regions.len()];
    let mut frame_entries: Vec<(usize, String)> = names
        .iter()
        .filter(|n| {
            n.starts_with(&format!("{prefix}frames/")) && n.to_ascii_lowercase().ends_with(".npz")
        })
        .filter_map(|n| region_index(n).map(|i| (i, n.clone())))
        .collect();
    frame_entries.sort_by_key(|(i, _)| *i);

    if frame_entries.is_empty() {
        warnings
            .push("no frames/regionN.npz found — trigger matching will be disabled".to_string());
    }

    for (idx, entry) in frame_entries {
        let bytes = pack_src.read(&entry)?;
        match frames_from_npz(&bytes) {
            Ok(frames) => {
                if idx < clips.len() {
                    if frames.is_empty() {
                        warnings.push(format!("{entry}: empty frame array"));
                    }
                    clips[idx] = Some(Clip { frames });
                } else {
                    warnings.push(format!(
                        "{entry}: region index {idx} is out of range ({} regions)",
                        pack.regions.len()
                    ));
                }
            }
            Err(e) => warnings.push(format!("{entry}: {e:#}")),
        }
    }

    for (i, clip) in clips.iter().enumerate() {
        if clip.is_none() {
            warnings.push(format!(
                "region #{i} ({}) has no captured frames; it will be skipped",
                pack.regions
                    .get(i)
                    .map(|r| if r.name.is_empty() {
                        r.id.as_str()
                    } else {
                        r.name.as_str()
                    })
                    .unwrap_or("?")
            ));
        }
    }

    // --- animation assets -------------------------------------------------
    let mut assets: Vec<Option<RawAsset>> = vec![None; pack.animations.len()];
    for (i, track) in pack.animations.iter().enumerate() {
        let asset_path = track.asset_path.trim();
        if asset_path.is_empty() {
            warnings.push(format!("track '{}' has no asset_path", track_label(track)));
            continue;
        }
        match read_asset(&mut pack_src, &mut extra_src, &prefix, asset_path) {
            Ok((source, bytes)) => {
                let sprite = resolve_sprite(
                    track.sprite.as_ref(),
                    asset_path,
                    &source,
                    &mut pack_src,
                    &mut extra_src,
                    &prefix,
                );
                match decode_asset(&source, &bytes, sprite.as_ref()) {
                    Ok(decoded) => {
                        log::debug!(
                            "asset {}: {} frame(s){}",
                            source,
                            decoded.frames.len(),
                            decoded
                                .frames
                                .first()
                                .map(|f| format!(", {}x{}", f.w, f.h))
                                .unwrap_or_default()
                        );
                        warnings.extend(decoded.warnings);
                        assets[i] = Some(RawAsset {
                            frames: decoded.frames,
                            source,
                        });
                    }
                    Err(e) => warnings.push(format!("track '{}': {e:#}", track_label(track))),
                }
            }
            Err(e) => warnings.push(format!("track '{}': {e:#}", track_label(track))),
        }
    }

    // --- embedded sounds (the editor stores absolute paths, not assets) ---
    let mut embedded_sounds = HashMap::new();
    collect_sounds(&mut pack_src, &mut embedded_sounds);
    if let Some(src) = extra_src.as_mut() {
        collect_sounds(src, &mut embedded_sounds);
    }

    // Legacy Python-literal configs are parsed with the strict, non-executing
    // parser.  Invalid or code-like content is reported and ignored.
    scan_legacy_configs(&mut pack_src, &names, &prefix, &mut warnings);

    Ok(RawPack {
        path,
        pack,
        meta,
        clips,
        assets,
        embedded_sounds,
        warnings,
    })
}

fn scan_legacy_configs(
    src: &mut Source,
    names: &[String],
    prefix: &str,
    warnings: &mut Vec<String>,
) {
    for name in names {
        if !name.starts_with(prefix) {
            continue;
        }
        let lower = name.to_ascii_lowercase();
        let is_mintera = lower.ends_with(".mintera");
        let is_mddo = lower.ends_with(".mddo");
        if !is_mintera && !is_mddo {
            continue;
        }
        let bytes = match src.read(name) {
            Ok(bytes) => bytes,
            Err(err) => {
                warnings.push(format!("{name}: config ignored: {err:#}"));
                continue;
            }
        };
        let text = match std::str::from_utf8(&bytes) {
            Ok(text) => text,
            Err(_) => {
                warnings.push(format!("{name}: config ignored (not UTF-8)"));
                continue;
            }
        };
        let result = if is_mintera {
            crate::mintera::parse_mintera(text).map(|_| ())
        } else {
            crate::mintera::parse_mddo(text).map(|_| ())
        };
        match result {
            Ok(()) => log::debug!("{name}: legacy config parsed as inert literals"),
            Err(err) => warnings.push(format!("{name}: unsafe/invalid config ignored: {err:#}")),
        }
    }
}

fn track_label(t: &AnimTrack) -> String {
    if t.name.is_empty() {
        t.id.clone()
    } else {
        t.name.clone()
    }
}

fn find_pack_entry(names: &[String]) -> Option<String> {
    names
        .iter()
        .filter(|n| n.as_str() == "pack.json" || n.ends_with("/pack.json"))
        .min_by_key(|n| n.matches('/').count())
        .cloned()
}

// ---------------------------------------------------------------------------
// Storage: a ZIP archive or an unpacked directory
// ---------------------------------------------------------------------------

/// Deeper nesting is rejected to avoid pathological directory trees.
const MAX_DIR_DEPTH: usize = 32;

/// A read-only view over the pack's files.  A `.mdaa` is just a ZIP, so any
/// archive works; an unpacked directory is accepted as well.
///
/// Entry names are normalised to `/`-separated paths relative to the source
/// root.  Archive members with absolute paths, drive letters or `..`
/// components are ignored: nothing is ever extracted, but this keeps lookups
/// well-defined and keeps the loader safe if exporting is added later.
struct Source {
    storage: Storage,
    root: PathBuf,
    /// Normalised entry name -> storage key (zip member name / relative path).
    index: HashMap<String, String>,
    /// Lower-cased normalised name -> normalised name (case-insensitive fallback).
    lower: HashMap<String, String>,
    names: Vec<String>,
    warnings: Vec<String>,
    /// Bytes read so far, used to enforce `MAX_TOTAL_UNPACKED_BYTES`.
    total_read: u64,
}

enum Storage {
    Archive(ZipArchive<File>),
    Dir,
}

impl Source {
    fn open(path: &Path) -> Result<Self> {
        let mut warnings = Vec::new();
        let mut index = HashMap::new();
        let mut lower = HashMap::new();
        let mut names = Vec::new();

        if path.is_dir() {
            names = walk_dir(path, &mut warnings)?;
            for name in &names {
                index.insert(name.clone(), name.clone());
                lower
                    .entry(name.to_ascii_lowercase())
                    .or_insert_with(|| name.clone());
            }
            return Ok(Self {
                storage: Storage::Dir,
                root: path.to_path_buf(),
                index,
                lower,
                names,
                warnings,
                total_read: 0,
            });
        }

        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let mut zip = match ZipArchive::new(file) {
            Ok(zip) => zip,
            Err(err) => {
                // A `.mdaa`/`.zip` that failed to parse is a corrupt archive,
                // not a single-file asset: keep the real error.
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .unwrap_or_default();
                if matches!(ext.as_str(), "mdaa" | "zip") {
                    return Err(err).with_context(|| {
                        format!("{} is not a valid ZIP/.mdaa archive", path.display())
                    });
                }
                // A lone asset/sound file is a valid one-entry source: expose
                // it under its own name next to its parent directory.
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().replace('\\', "/"))
                    .with_context(|| format!("{} has no file name", path.display()))?;
                let root = path.parent().unwrap_or(Path::new(".")).to_path_buf();
                log::info!("asset file source: {} ({name})", path.display());
                return Ok(Self {
                    storage: Storage::Dir,
                    root,
                    index: HashMap::from([(name.clone(), name.clone())]),
                    lower: HashMap::from([(name.to_ascii_lowercase(), name.clone())]),
                    names: vec![name],
                    warnings,
                    total_read: 0,
                });
            }
        };

        if zip.len() > MAX_ARCHIVE_ENTRIES {
            bail!(
                "archive has too many entries ({}, limit {MAX_ARCHIVE_ENTRIES})",
                zip.len()
            );
        }

        for i in 0..zip.len() {
            // `enclosed_name()` is the authoritative Zip Slip check: it rejects
            // absolute paths and names that escape the archive root.  Only
            // entries that pass it are exposed to the rest of the loader.
            let (original, enclosed) = {
                let entry = match zip.by_index_raw(i) {
                    Ok(entry) => entry,
                    Err(err) => {
                        warnings.push(format!("archive entry #{i} ignored: {err}"));
                        continue;
                    }
                };
                if entry.is_dir() {
                    continue; // directory entry
                }
                let original = entry.name().map(|name| name.to_string()).ok();
                let enclosed = entry.enclosed_name();
                (original, enclosed)
            };

            let Some(original) = original else {
                warnings.push(format!("archive entry #{i} ignored: non-UTF-8 name"));
                continue;
            };
            let Some(enclosed) = enclosed else {
                warnings.push(format!(
                    "archive entry ignored (absolute path or '..'): {original}"
                ));
                continue;
            };
            let enclosed = enclosed.to_string_lossy().replace('\\', "/");
            match sanitize_relative_path(&enclosed) {
                Ok(name) => {
                    if index.contains_key(&name) {
                        warnings.push(format!("duplicate archive entry ignored: {original}"));
                        continue;
                    }
                    names.push(name.clone());
                    index.insert(name.clone(), original);
                    lower
                        .entry(name.to_ascii_lowercase())
                        .or_insert_with(|| name.clone());
                }
                Err(err) => warnings.push(format!("archive entry ignored ({err}): {original}")),
            }
        }
        names.sort();

        Ok(Self {
            storage: Storage::Archive(zip),
            root: path.to_path_buf(),
            index,
            lower,
            names,
            warnings,
            total_read: 0,
        })
    }

    fn read(&mut self, name: &str) -> Result<Vec<u8>> {
        let total_read = self.total_read;
        let out = match &mut self.storage {
            Storage::Archive(zip) => {
                // Only entries that passed `enclosed_name()` are indexed, so
                // refusing unknown names here also prevents reading a raw
                // (unsafe) member by an attacker-controlled string.
                let key = self
                    .index
                    .get(name)
                    .cloned()
                    .with_context(|| format!("unknown archive member {name}"))?;
                let entry = zip
                    .by_name(&key)
                    .with_context(|| format!("missing archive member {name}"))?;

                let declared = entry.size();
                if declared > MAX_ENTRY_BYTES {
                    bail!(
                        "archive member {name} is too large ({declared} bytes, limit {MAX_ENTRY_BYTES})"
                    );
                }
                let remaining = MAX_TOTAL_UNPACKED_BYTES.saturating_sub(total_read);
                let cap = MAX_ENTRY_BYTES.min(remaining).saturating_add(1);
                let mut out = Vec::with_capacity(declared.min(cap) as usize);
                entry
                    .take(cap)
                    .read_to_end(&mut out)
                    .with_context(|| format!("cannot read archive member {name}"))?;
                if out.len() as u64 > MAX_ENTRY_BYTES {
                    bail!("archive member {name} exceeded the {MAX_ENTRY_BYTES}-byte limit");
                }
                out
            }
            Storage::Dir => {
                let path = resolve_safe_asset_path(&self.root, name)?;
                read_file_limited(&path)?
            }
        };

        self.total_read = self
            .total_read
            .checked_add(out.len() as u64)
            .context("pack size overflow")?;
        if self.total_read > MAX_TOTAL_UNPACKED_BYTES {
            bail!("pack exceeds the {MAX_TOTAL_UNPACKED_BYTES}-byte unpacked-size limit");
        }
        Ok(out)
    }

    /// Directory that holds files *next to* the source on disk: the source
    /// itself for an unpacked pack, or the archive's parent folder.
    fn base_dir(&self) -> &Path {
        match self.storage {
            Storage::Dir => &self.root,
            Storage::Archive(_) => self.root.parent().unwrap_or(Path::new(".")),
        }
    }

    /// Locate an entry by relative path, then by path suffix, then by file
    /// name.  This is what makes assets inside nested directories work.
    fn find_entry(&self, want: &str) -> Option<String> {
        let norm = want.replace('\\', "/");
        let norm = norm.trim_start_matches("./");
        if norm.is_empty() {
            return None;
        }

        if self.index.contains_key(norm) {
            return Some(norm.to_string());
        }

        // Nested location: "assets/hero.png" inside "wrapper/assets/hero.png".
        let suffix = format!("/{norm}");
        if let Some(name) = self.names.iter().find(|n| n.ends_with(&suffix)) {
            return Some(name.clone());
        }

        // Case-insensitive variants (archives made on Windows).
        let lower_norm = norm.to_ascii_lowercase();
        if let Some(name) = self.lower.get(&lower_norm) {
            return Some(name.clone());
        }
        let lower_suffix = format!("/{lower_norm}");
        if let Some(name) = self
            .names
            .iter()
            .find(|n| n.to_ascii_lowercase().ends_with(&lower_suffix))
        {
            return Some(name.clone());
        }

        // Last resort: same file name in any (possibly nested) directory.
        let base = norm.rsplit('/').next()?.to_ascii_lowercase();
        self.names
            .iter()
            .filter(|n| {
                n.rsplit('/')
                    .next()
                    .map(|b| b.to_ascii_lowercase() == base)
                    .unwrap_or(false)
            })
            .min_by_key(|n| (n.matches('/').count(), n.len()))
            .cloned()
    }
}

fn walk_dir(root: &Path, warnings: &mut Vec<String>) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut stack = vec![(root.to_path_buf(), String::new(), 0usize)];

    while let Some((dir, rel, depth)) = stack.pop() {
        if depth > MAX_DIR_DEPTH {
            warnings.push(format!(
                "directory nesting deeper than {MAX_DIR_DEPTH} skipped: {}",
                dir.display()
            ));
            continue;
        }
        let entries = std::fs::read_dir(&dir)
            .with_context(|| format!("cannot read directory {}", dir.display()))?;
        for entry in entries {
            let entry = entry?;
            let file_type = entry.file_type()?;
            // Never follow symlinks: avoids cycles and escaping the pack root.
            if file_type.is_symlink() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().replace('\\', "/");
            if name.is_empty() || name == "." || name == ".." {
                continue;
            }
            let child = if rel.is_empty() {
                name
            } else {
                format!("{rel}/{name}")
            };
            if file_type.is_dir() {
                stack.push((entry.path(), child, depth + 1));
            } else if file_type.is_file() {
                out.push(child);
            }
        }
    }

    out.sort();
    Ok(out)
}

fn is_sound_ext(lower: &str) -> bool {
    lower.ends_with(".wav")
        || lower.ends_with(".mp3")
        || lower.ends_with(".ogg")
        || lower.ends_with(".oga")
        || lower.ends_with(".flac")
        || lower.ends_with(".m4a")
        || lower.ends_with(".mp4")
        || lower.ends_with(".aac")
}

fn collect_sounds(src: &mut Source, out: &mut HashMap<String, Vec<u8>>) {
    for name in src.names.clone() {
        let lower = name.to_ascii_lowercase();
        if !is_sound_ext(&lower) {
            continue;
        }
        let Some(base) = name.rsplit('/').next() else {
            continue;
        };
        let key = base.to_ascii_lowercase();
        // The pack itself wins over the extra assets source.
        if out.contains_key(&key) {
            continue;
        }
        if let Ok(bytes) = src.read(&name) {
            out.insert(key, bytes);
        }
    }
}

fn region_index(name: &str) -> Option<usize> {
    let base = name.rsplit('/').next()?;
    let lower = base.to_ascii_lowercase();
    let stem = lower.strip_suffix(".npz")?;
    let digits: String = stem.chars().filter(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn frames_from_npz(bytes: &[u8]) -> Result<Vec<RgbFrame>> {
    let mut inner = ZipArchive::new(Cursor::new(bytes)).context("npz is not a zip archive")?;
    if inner.len() > 64 {
        bail!("npz has too many members ({})", inner.len());
    }
    // np.savez_compressed(..., frames=arr) writes exactly one member: frames.npy
    let mut member = None;
    for i in 0..inner.len() {
        let name = inner
            .name_for_index(i)
            .and_then(|name| name.ok())
            .map(|name| name.to_string())
            .unwrap_or_default();
        if name.to_ascii_lowercase().ends_with(".npy") {
            member = Some(i);
            break;
        }
    }
    let member = member.context("npz contains no .npy member")?;
    let (declared, raw_name) = {
        let entry = inner
            .by_index_raw(member)
            .context("cannot open npz member")?;
        if entry.enclosed_name().is_none() {
            bail!("npz member has an unsafe archive path");
        }
        (entry.size(), entry.name().map(|name| name.to_string()).ok())
    };
    if declared > MAX_ENTRY_BYTES {
        bail!("npz member is too large ({declared} bytes, limit {MAX_ENTRY_BYTES})");
    }
    let mut buf = Vec::with_capacity(declared.min(MAX_ENTRY_BYTES) as usize);
    let entry = inner
        .by_name(raw_name.as_deref().unwrap_or("frames.npy"))
        .context("cannot open npz member")?;
    entry
        .take(MAX_ENTRY_BYTES.saturating_add(1))
        .read_to_end(&mut buf)
        .context("cannot read npz member")?;
    if buf.len() as u64 > MAX_ENTRY_BYTES {
        bail!("npz member exceeded the {MAX_ENTRY_BYTES}-byte limit");
    }
    let arr = parse_npy(&buf)?;
    frames_from_npy(&arr)
}

fn checked_frame_geometry(t: usize, h: usize, w: usize) -> Result<()> {
    if t == 0 {
        return Ok(());
    }
    if h == 0 || w == 0 {
        bail!("frame array has zero dimensions");
    }
    if h > MAX_IMAGE_SIDE as usize || w > MAX_IMAGE_SIDE as usize {
        bail!("frame is {w}x{h}, larger than the {MAX_IMAGE_SIDE}x{MAX_IMAGE_SIDE} limit");
    }
    if t > MAX_ANIMATION_FRAMES {
        bail!("clip has {t} frames, limit {MAX_ANIMATION_FRAMES}");
    }
    let pixels = (t as u64)
        .checked_mul(h as u64)
        .and_then(|value| value.checked_mul(w as u64))
        .context("frame array size overflow")?;
    if pixels > MAX_NPY_ELEMENTS {
        bail!("clip has too many pixels ({pixels})");
    }
    let decoded = pixels.checked_mul(3).context("frame array size overflow")?;
    if decoded > MAX_ANIMATION_BYTES {
        bail!("clip would need {decoded} decoded bytes, limit {MAX_ANIMATION_BYTES}");
    }
    Ok(())
}

fn frames_from_npy(arr: &crate::npy::NpyArray) -> Result<Vec<RgbFrame>> {
    let shape = &arr.shape;
    let mut out = Vec::new();

    match shape.as_slice() {
        // (T, H, W, C)
        &[t, h, w, c] => {
            if c != 1 && c != 3 && c != 4 {
                bail!("unsupported frame channel count {c}");
            }
            checked_frame_geometry(t, h, w)?;
            let frame_bytes = (w as u64)
                .checked_mul(h as u64)
                .and_then(|value| value.checked_mul(3))
                .context("frame size overflow")?;
            let frame_capacity =
                usize::try_from(frame_bytes).context("frame is too large for this platform")?;
            for ti in 0..t {
                let mut data = Vec::with_capacity(frame_capacity);
                for y in 0..h {
                    for x in 0..w {
                        let base = ((ti * h + y) * w + x) * c;
                        if c == 1 {
                            let v = arr.sample_u8(base);
                            data.extend_from_slice(&[v, v, v]);
                        } else {
                            data.push(arr.sample_u8(base));
                            data.push(arr.sample_u8(base + 1));
                            data.push(arr.sample_u8(base + 2));
                        }
                    }
                }
                out.push(RgbFrame { w, h, data });
            }
        }
        // (T, H, W) grayscale
        &[t, h, w] => {
            checked_frame_geometry(t, h, w)?;
            let frame_bytes = (w as u64)
                .checked_mul(h as u64)
                .and_then(|value| value.checked_mul(3))
                .context("frame size overflow")?;
            let frame_capacity =
                usize::try_from(frame_bytes).context("frame is too large for this platform")?;
            for ti in 0..t {
                let mut data = Vec::with_capacity(frame_capacity);
                for i in 0..w * h {
                    let v = arr.sample_u8(ti * w * h + i);
                    data.extend_from_slice(&[v, v, v]);
                }
                out.push(RgbFrame { w, h, data });
            }
        }
        // (H, W) single grayscale frame
        &[h, w] => {
            checked_frame_geometry(1, h, w)?;
            let frame_bytes = (w as u64)
                .checked_mul(h as u64)
                .and_then(|value| value.checked_mul(3))
                .context("frame size overflow")?;
            let frame_capacity =
                usize::try_from(frame_bytes).context("frame is too large for this platform")?;
            let mut data = Vec::with_capacity(frame_capacity);
            for i in 0..w * h {
                let v = arr.sample_u8(i);
                data.extend_from_slice(&[v, v, v]);
            }
            out.push(RgbFrame { w, h, data });
        }
        other => bail!("unsupported frame array shape {other:?}"),
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Assets
// ---------------------------------------------------------------------------

fn read_asset(
    pack_src: &mut Source,
    extra_src: &mut Option<Source>,
    prefix: &str,
    asset_path: &str,
) -> Result<(String, Vec<u8>)> {
    let norm = asset_path.replace('\\', "/");
    let base = norm.rsplit('/').next().unwrap_or(&norm);

    // 1) Where the pack expects it (relative to pack.json), then wherever it
    //    actually is inside the pack (nested folders included).
    for candidate in [format!("{prefix}{norm}"), norm.clone()] {
        if let Some(found) = pack_src.find_entry(&candidate) {
            let bytes = pack_src.read(&found)?;
            return Ok((found, bytes));
        }
    }

    // 2) The explicit extra assets archive/directory.
    if let Some(src) = extra_src.as_mut() {
        if let Some(found) = src.find_entry(&norm) {
            let bytes = src.read(&found)?;
            return Ok((found, bytes));
        }
    }

    // 3) Files sitting next to the pack on disk.  This makes an unpacked pack
    //    directory usable, and lets a `.mdaa` keep its assets beside it.
    //    Every lookup is contained to the source root: a pack's `asset_path`
    //    can never read `/etc/passwd`, `C:\Windows\...` or any other path
    //    outside the pack/assets root.
    let mut roots = vec![pack_src.base_dir().to_path_buf()];
    if let Some(src) = extra_src.as_ref() {
        roots.push(src.base_dir().to_path_buf());
    }
    let disk_candidates = [
        asset_path.to_string(),
        format!("assets/{base}"),
        base.to_string(),
    ];
    for root in &roots {
        for rel in &disk_candidates {
            let Ok(candidate) = resolve_safe_asset_path(root, rel) else {
                continue;
            };
            if candidate.is_file() {
                let bytes = read_file_limited(&candidate)?;
                return Ok((candidate.to_string_lossy().into_owned(), bytes));
            }
        }
    }

    let hint = if extra_src.is_some() {
        " (also searched the assets source)"
    } else {
        " (tip: load an assets archive/folder for packs with missing assets)"
    };
    bail!("asset not found: {asset_path}{hint}")
}

struct DecodedAsset {
    frames: Vec<AssetFrame>,
    warnings: Vec<String>,
}

impl DecodedAsset {
    fn new(frames: Vec<AssetFrame>) -> Self {
        Self {
            frames,
            warnings: Vec::new(),
        }
    }
}

fn image_decoder_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_SIDE);
    limits.max_image_height = Some(MAX_IMAGE_SIDE);
    limits.max_alloc = Some(MAX_IMAGE_ALLOC_BYTES);
    limits
}

fn ensure_image_dimensions(w: u32, h: u32, source: &str) -> Result<()> {
    if w == 0 || h == 0 {
        bail!("{source}: image has zero dimensions");
    }
    if w > MAX_IMAGE_SIDE || h > MAX_IMAGE_SIDE {
        bail!(
            "{source}: image is {w}x{h}, larger than the {MAX_IMAGE_SIDE}x{MAX_IMAGE_SIDE} limit"
        );
    }
    Ok(())
}

/// Decode a static image through `ImageReader` so the decoder enforces width,
/// height and allocation limits before allocating the pixel buffer.
fn decode_static_image(bytes: &[u8], source: &str) -> Result<image::DynamicImage> {
    let mut reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .with_context(|| format!("cannot inspect image {source}"))?;
    reader.limits(image_decoder_limits());
    let img = reader
        .decode()
        .with_context(|| format!("cannot decode image {source}"))?;
    ensure_image_dimensions(img.width(), img.height(), source)?;
    Ok(img)
}

/// Validate dimensions, frame count and total allocation for decoded frames.
fn validate_asset_frames(frames: &[AssetFrame], source: &str) -> Result<()> {
    if frames.is_empty() {
        bail!("{source}: decoder produced no frames");
    }
    if frames.len() > MAX_ANIMATION_FRAMES {
        bail!(
            "{source}: animation has {} frames, limit {MAX_ANIMATION_FRAMES}",
            frames.len()
        );
    }
    let mut total = 0u64;
    for frame in frames {
        ensure_image_dimensions(frame.w, frame.h, source)?;
        let expected = (frame.w as u64)
            .checked_mul(frame.h as u64)
            .and_then(|v| v.checked_mul(4))
            .context("frame size overflow")?;
        if frame.lz4_compressed.is_empty() {
            bail!("{source}: compressed frame buffer is empty");
        }
        total = total
            .checked_add(expected)
            .context("animation size overflow")?;
        if total > MAX_ANIMATION_BYTES {
            bail!("{source}: decoded animation exceeds the {MAX_ANIMATION_BYTES}-byte limit");
        }
    }
    Ok(())
}

fn decode_asset(source: &str, bytes: &[u8], sprite: Option<&SpriteSheet>) -> Result<DecodedAsset> {
    let lower = source.to_ascii_lowercase();

    // A sprite sheet is a single static image cut into cells, so it takes
    // precedence over animated decoding.
    if let Some(cfg) = sprite {
        let img = decode_static_image(bytes, source)
            .with_context(|| format!("cannot decode sprite sheet {source}"))?;
        let frames = slice_sprite_sheet(&img.to_rgba8(), cfg)?;
        validate_asset_frames(&frames, source)?;
        let mut decoded = DecodedAsset::new(frames);
        if lower.ends_with(".gif") || lower.ends_with(".webp") || lower.ends_with(".apng") {
            decoded.warnings.push(format!(
                "{source}: sprite layout applied to the first frame of an animated image"
            ));
        }
        return Ok(decoded);
    }

    if lower.ends_with(".gif")
        || lower.ends_with(".webp")
        || lower.ends_with(".apng")
        || lower.ends_with(".png")
        || lower.ends_with(".mof")
    {
        let frames = anima_ai::decode_animation_asset(bytes, Some(source))?;
        let frames = convert_ai_frames(frames, source)?;
        return Ok(DecodedAsset::new(frames));
    }
    if is_video_ext(&lower) {
        let mut warnings = Vec::new();
        let frames = decode_video(source, bytes, &mut warnings)?;
        return Ok(DecodedAsset { frames, warnings });
    }

    let rgba = decode_static_image(bytes, source)?.to_rgba8();
    let frame = AssetFrame::from_rgba_downscaled(
        rgba.width(),
        rgba.height(),
        rgba.into_raw(),
        33,
        FOXBAT_MAX_FRAME_SIDE,
    );
    validate_asset_frames(std::slice::from_ref(&frame), source)?;
    Ok(DecodedAsset::new(vec![frame]))
}

/// Normalize a decoded frame delay in milliseconds, guarding against zero delays.
pub fn normalize_frame_delay_ms(raw_ms: u32) -> u32 {
    if raw_ms == 0 {
        100
    } else {
        raw_ms.max(10)
    }
}

fn convert_ai_frames(frames: Vec<anima_ai::AnimationFrame>, source: &str) -> Result<Vec<AssetFrame>> {
    let out: Vec<AssetFrame> = frames
        .into_iter()
        .take(MAX_ANIMATION_FRAMES)
        .map(|f| {
            AssetFrame::from_rgba_downscaled(
                f.w,
                f.h,
                f.rgba,
                normalize_frame_delay_ms(f.delay_ms),
                FOXBAT_MAX_FRAME_SIDE,
            )
        })
        .collect();
    validate_asset_frames(&out, source)?;
    Ok(out)
}

fn is_standalone_animation_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            matches!(
                e.to_ascii_lowercase().as_str(),
                "apng" | "png" | "gif" | "webp" | "mof"
            )
        })
        .unwrap_or(false)
}

fn build_standalone_raw_pack(path: PathBuf, frames: Vec<AssetFrame>, prefix: &str) -> RawPack {
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "overlay".to_string());
    let title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("Overlay")
        .to_string();
    let pack = Pack {
        id: format!("{prefix}:{title}"),
        name: title.clone(),
        animations: vec![AnimTrack {
            id: format!("{prefix}-0"),
            name: title,
            asset_path: file_name,
            start_visible: true,
            interactive: true,
            draggable: true,
            ..Default::default()
        }],
        ..Default::default()
    };
    let source = path.to_string_lossy().into_owned();
    RawPack {
        path,
        pack,
        meta: Meta::default(),
        clips: Vec::new(),
        assets: vec![Some(RawAsset { frames, source })],
        embedded_sounds: HashMap::new(),
        warnings: Vec::new(),
    }
}

const FCACHE_MAGIC: &[u8; 8] = b"FCACHE01";

fn foxbat_cache_dir() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("foxbat").join("cache"));
        }
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache").join("foxbat").join("cache"))
}

fn fcache_key_for_path(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);

    // Dual 64-bit FNV-1a hash (128-bit key) over canonical path, size, mtime, and downscale cap.
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    let feed = |bytes: &[u8], a: &mut u64, b: &mut u64| {
        for &byte in bytes {
            *a ^= byte as u64;
            *a = a.wrapping_mul(0x100000001b3);
            *b = b.wrapping_mul(0x100000001b3);
            *b ^= byte as u64;
        }
    };
    feed(FCACHE_MAGIC, &mut h1, &mut h2);
    feed(canon.to_string_lossy().as_bytes(), &mut h1, &mut h2);
    feed(&meta.len().to_le_bytes(), &mut h1, &mut h2);
    feed(&mtime_ns.to_le_bytes(), &mut h1, &mut h2);
    feed(&FOXBAT_MAX_FRAME_SIDE.to_le_bytes(), &mut h1, &mut h2);
    Some(format!("{h1:016x}{h2:016x}"))
}

fn fcache_path_for_source(path: &Path) -> Option<PathBuf> {
    let dir = foxbat_cache_dir()?;
    let key = fcache_key_for_path(path)?;
    Some(dir.join(format!("{key}.fcache")))
}

fn fcache_load_from_file(cache_path: &Path) -> Option<Vec<AssetFrame>> {
    let file = File::open(cache_path).ok()?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).ok()?;
    if &magic != FCACHE_MAGIC {
        return None;
    }
    let mut buf4 = [0u8; 4];
    r.read_exact(&mut buf4).ok()?;
    let count = u32::from_le_bytes(buf4) as usize;
    if count == 0 || count > MAX_ANIMATION_FRAMES {
        return None;
    }
    let mut frames = Vec::with_capacity(count);
    for _ in 0..count {
        r.read_exact(&mut buf4).ok()?;
        let w = u32::from_le_bytes(buf4);
        r.read_exact(&mut buf4).ok()?;
        let h = u32::from_le_bytes(buf4);
        r.read_exact(&mut buf4).ok()?;
        let delay_ms = u32::from_le_bytes(buf4);
        r.read_exact(&mut buf4).ok()?;
        let clen = u32::from_le_bytes(buf4) as usize;
        if w == 0
            || h == 0
            || w > MAX_IMAGE_SIDE
            || h > MAX_IMAGE_SIDE
            || clen == 0
            || clen as u64 > MAX_ENTRY_BYTES
        {
            return None;
        }
        let mut lz4_compressed = vec![0u8; clen];
        r.read_exact(&mut lz4_compressed).ok()?;
        frames.push(AssetFrame {
            w,
            h,
            lz4_compressed,
            delay_ms: normalize_frame_delay_ms(delay_ms),
        });
    }
    Some(frames)
}

fn fcache_save_to_file(cache_path: &Path, frames: &[AssetFrame]) -> Result<()> {
    if frames.is_empty() || frames.len() > MAX_ANIMATION_FRAMES {
        return Ok(());
    }
    if let Some(parent) = cache_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_path = cache_path.with_extension(format!("fcache.tmp.{}", std::process::id()));
    {
        let file = File::create(&tmp_path)?;
        let mut w = BufWriter::new(file);
        w.write_all(FCACHE_MAGIC)?;
        w.write_all(&(frames.len() as u32).to_le_bytes())?;
        for f in frames {
            w.write_all(&f.w.to_le_bytes())?;
            w.write_all(&f.h.to_le_bytes())?;
            w.write_all(&f.delay_ms.to_le_bytes())?;
            let clen: u32 = f
                .lz4_compressed
                .len()
                .try_into()
                .context("compressed frame exceeds u32")?;
            w.write_all(&clen.to_le_bytes())?;
            w.write_all(&f.lz4_compressed)?;
        }
        w.flush()?;
    }
    if let Err(err) = std::fs::rename(&tmp_path, cache_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

fn load_standalone_animation_pack(path: PathBuf) -> Result<RawPack> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();

    let cache_path = fcache_path_for_source(&path);
    if let Some(cp) = cache_path.as_deref() {
        if let Some(cached_frames) = fcache_load_from_file(cp) {
            let prefix = if ext.is_empty() { "anim" } else { &ext };
            return Ok(build_standalone_raw_pack(path, cached_frames, prefix));
        }
    }

    if ext == "png" {
        let frames = anima_ai::decode_apng_frames_from_path(&path)
            .with_context(|| format!("failed to decode APNG overlay {}", path.display()))?;
        if frames.is_empty() {
            bail!(
                "{} is a static PNG (missing APNG acTL animation chunk); use Asset Prep or Sprite Sheet import",
                path.display()
            );
        }
        let frames = convert_ai_frames(frames, &path.to_string_lossy())?;
        if let Some(cp) = cache_path.as_deref() {
            if let Err(err) = fcache_save_to_file(cp, &frames) {
                log::warn!("failed to write fcache {}: {err}", cp.display());
            }
        }
        return Ok(build_standalone_raw_pack(path, frames, "apng"));
    }

    let raw_frames = anima_ai::decode_animation_asset_from_path(&path)
        .with_context(|| format!("failed to decode animation {}", path.display()))?;
    if raw_frames.is_empty() {
        bail!("{} produced zero animation frames", path.display());
    }
    let frames = convert_ai_frames(raw_frames, &path.to_string_lossy())?;
    if let Some(cp) = cache_path.as_deref() {
        if let Err(err) = fcache_save_to_file(cp, &frames) {
            log::warn!("failed to write fcache {}: {err}", cp.display());
        }
    }
    let prefix = if ext.is_empty() { "anim" } else { &ext };
    Ok(build_standalone_raw_pack(path, frames, prefix))
}

/// Load a static image (`.png`, `.jpg`, `.webp`, …) as a sliced sprite-sheet pack.
pub fn load_sprite_sheet_pack(
    path: impl AsRef<Path>,
    cols: u32,
    rows: u32,
    max_frames: Option<usize>,
    frame_delay_ms: u32,
) -> Result<RawPack> {
    let path = path.as_ref().to_path_buf();
    let bytes = read_file_limited(&path)?;
    let source = path.to_string_lossy().into_owned();
    let rgba = decode_static_image(&bytes, &source)?.to_rgba8();
    let delay = std::time::Duration::from_millis(normalize_frame_delay_ms(frame_delay_ms) as u64);
    let raw_frames = anima_ai::slice_sprite_sheet(rgba, cols, rows, max_frames, delay);
    if raw_frames.is_empty() {
        bail!(
            "sprite sheet {} ({cols}x{rows}) produced zero frames",
            path.display()
        );
    }
    let frames = convert_ai_frames(raw_frames, &source)?;
    Ok(build_standalone_raw_pack(path, frames, "spritesheet"))
}

// ---------------------------------------------------------------------------
// Sprite sheets
// ---------------------------------------------------------------------------

/// Cut a sprite-sheet image into frames, row-major, using the same cell maths
/// as AnimaEngine's sprite editor (`start_frame` is 1-based).
fn slice_sprite_sheet(img: &image::RgbaImage, cfg: &SpriteSheet) -> Result<Vec<AssetFrame>> {
    let (w, h) = img.dimensions();
    ensure_image_dimensions(w, h, "sprite sheet")?;
    let fw = cfg.frame_width.max(1);
    let fh = cfg.frame_height.max(1);
    if fw > MAX_IMAGE_SIDE || fh > MAX_IMAGE_SIDE {
        bail!("sprite cell is {fw}x{fh}, larger than the {MAX_IMAGE_SIDE}x{MAX_IMAGE_SIDE} limit");
    }
    let step_x = fw
        .checked_add(cfg.spacing_x)
        .filter(|value| *value > 0)
        .context("sprite horizontal step is invalid")?;
    let step_y = fh
        .checked_add(cfg.spacing_y)
        .filter(|value| *value > 0)
        .context("sprite vertical step is invalid")?;

    if cfg.padding_left >= w || cfg.padding_top >= h {
        bail!("sprite padding is outside the {w}x{h} sheet");
    }

    let cols = cfg
        .columns
        .unwrap_or_else(|| (w - cfg.padding_left + cfg.spacing_x) / step_x)
        .clamp(1, MAX_SPRITE_FRAMES);
    let rows = cfg
        .rows
        .unwrap_or_else(|| (h - cfg.padding_top + cfg.spacing_y) / step_y)
        .clamp(1, MAX_SPRITE_FRAMES);
    let count = cfg
        .count
        .unwrap_or_else(|| cols.saturating_mul(rows))
        .clamp(1, MAX_SPRITE_FRAMES);
    let start = cfg.start_frame.saturating_sub(1);

    let raw_delay = cfg
        .frame_time_ms
        .or_else(|| {
            cfg.fps
                .filter(|f| *f > 0.0 && f.is_finite())
                .map(|f| (1000.0 / f).round() as u32)
        })
        .unwrap_or(100);
    let delay = normalize_frame_delay_ms(raw_delay);

    let frame_bytes = (fw as u64)
        .checked_mul(fh as u64)
        .and_then(|value| value.checked_mul(4))
        .context("sprite cell size overflow")?;
    let mut frames = Vec::with_capacity(count as usize);
    for i in 0..count {
        let cell = start as u64 + i as u64;
        let col = (cell % cols as u64) as u32;
        let row = (cell / cols as u64) as u32;
        if row >= rows {
            break;
        }
        let left = cfg.padding_left as u64 + col as u64 * step_x as u64;
        let top = cfg.padding_top as u64 + row as u64 * step_y as u64;
        if left + fw as u64 > w as u64 || top + fh as u64 > h as u64 {
            break;
        }
        let left = left as u32;
        let top = top as u32;

        let mut rgba = Vec::with_capacity(frame_bytes as usize);
        for y in top..top + fh {
            let start = ((y as usize * w as usize + left as usize) * 4) as usize;
            let end = start + fw as usize * 4;
            rgba.extend_from_slice(&img.as_raw()[start..end]);
        }
        frames.push(AssetFrame::from_rgba_downscaled(
            fw,
            fh,
            rgba,
            delay,
            FOXBAT_MAX_FRAME_SIDE,
        ));
    }

    if frames.is_empty() {
        bail!(
            "sprite layout produced no frames ({}x{} cells, start_frame={})",
            fw,
            fh,
            cfg.start_frame
        );
    }
    Ok(frames)
}

/// Find a sprite layout for a track: inline track config first, then sidecar
/// `<asset>.sprite.json`, then a pack-level `sprite_config.json` keyed by asset
/// path (the format written by AnimaEngine's sprite editor).
fn resolve_sprite(
    inline: Option<&SpriteSheet>,
    asset_path: &str,
    source: &str,
    pack_src: &mut Source,
    extra_src: &mut Option<Source>,
    prefix: &str,
) -> Option<SpriteSheet> {
    if let Some(cfg) = inline {
        return Some(cfg.clone());
    }

    let mut disk_roots = vec![pack_src.base_dir().to_path_buf()];
    if let Some(src) = extra_src.as_ref() {
        disk_roots.push(src.base_dir().to_path_buf());
    }

    // Sidecar next to the asset: inside the pack, in the assets source, or on
    // disk.  `source` is already the located entry name.
    let mut sidecars = vec![format!("{source}.sprite.json")];
    if let Some(base) = asset_path.replace('\\', "/").rsplit('/').next() {
        sidecars.push(format!("{prefix}assets/{base}.sprite.json"));
        sidecars.push(format!("assets/{base}.sprite.json"));
    }
    for entry in sidecars {
        if let Some(bytes) = read_any(pack_src, extra_src, &entry) {
            if let Ok(cfg) = serde_json::from_slice::<SpriteSheet>(&bytes) {
                return Some(cfg);
            }
        }
        for root in &disk_roots {
            let Ok(fs) = resolve_safe_asset_path(root, &entry) else {
                continue;
            };
            if let Ok(bytes) = read_file_limited(&fs) {
                if let Ok(cfg) = serde_json::from_slice::<SpriteSheet>(&bytes) {
                    return Some(cfg);
                }
            }
        }
    }

    // Pack-level map: { "assets/hero.png": { ...sprite config... } }
    for entry in [
        format!("{prefix}sprite_config.json"),
        "sprite_config.json".to_string(),
    ] {
        if let Some(bytes) = read_any(pack_src, extra_src, &entry) {
            if let Ok(map) = serde_json::from_slice::<HashMap<String, SpriteSheet>>(&bytes) {
                if let Some(cfg) = lookup_sprite(&map, asset_path, source) {
                    return Some(cfg);
                }
            }
        }
    }

    None
}

/// Read an entry from the pack, then from the extra assets source.
fn read_any(pack_src: &mut Source, extra_src: &mut Option<Source>, name: &str) -> Option<Vec<u8>> {
    if let Some(found) = pack_src.find_entry(name) {
        if let Ok(bytes) = pack_src.read(&found) {
            return Some(bytes);
        }
    }
    if let Some(src) = extra_src.as_mut() {
        if let Some(found) = src.find_entry(name) {
            if let Ok(bytes) = src.read(&found) {
                return Some(bytes);
            }
        }
    }
    None
}

fn lookup_sprite(
    map: &HashMap<String, SpriteSheet>,
    asset_path: &str,
    source: &str,
) -> Option<SpriteSheet> {
    let norm = asset_path.replace('\\', "/");
    let base = norm.rsplit('/').next().unwrap_or(&norm);
    let source_norm = source.replace('\\', "/");

    if let Some(cfg) = map.get(&norm).or_else(|| map.get(&source_norm)) {
        return Some(cfg.clone());
    }
    // The sprite editor stores keys as `<path><state>` (e.g. "hero.pngstatic"),
    // so fall back to the longest key that starts with the asset path/basename.
    map.iter()
        .filter(|(key, _)| {
            let key = key.replace('\\', "/");
            let key_base = key.rsplit('/').next().unwrap_or(&key);
            key.starts_with(&norm) || key_base.starts_with(base) || key == source_norm
        })
        .max_by_key(|(key, _)| key.len())
        .map(|(_, cfg)| cfg.clone())
}

// ---------------------------------------------------------------------------
// Video (MP4 / WebM / MOV / …)
// ---------------------------------------------------------------------------

fn is_video_ext(lower: &str) -> bool {
    [
        ".mp4", ".m4v", ".webm", ".mov", ".mkv", ".avi", ".ogv", ".mpg", ".mpeg",
    ]
    .iter()
    .any(|ext| lower.ends_with(ext))
}

/// Videos are decoded with the system `ffmpeg`, which keeps the runner free of
/// codec-specific native dependencies and covers MP4/H.264, WebM/VP9, MOV,
/// MKV, AVI, …  A few hundred frames are capped so a feature film cannot eat
/// all memory.
fn decode_video(source: &str, bytes: &[u8], warnings: &mut Vec<String>) -> Result<Vec<AssetFrame>> {
    const MAX_FRAMES: usize = 1800;
    const MAX_BYTES: usize = 192 * 1024 * 1024;
    const MAX_SIDE: u32 = 4096;

    if bytes.len() as u64 > MAX_ENTRY_BYTES {
        bail!(
            "{source}: video is too large ({} bytes, limit {MAX_ENTRY_BYTES})",
            bytes.len()
        );
    }

    // Always stage the *bytes we already read from the pack*.  Looking up
    // `source` on the filesystem would let a pack reference arbitrary files in
    // the process working directory.
    let ext = Path::new(source)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .filter(|e| !e.is_empty() && e.len() <= 8 && e.chars().all(|c| c.is_ascii_alphanumeric()))
        .unwrap_or_else(|| "mp4".to_string());
    let path = std::env::temp_dir().join(format!(
        "anima-runner-{}-{}.{}",
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        ext
    ));
    std::fs::write(&path, bytes)
        .with_context(|| format!("cannot stage video asset at {}", path.display()))?;
    // Deleted on drop, including on early returns below.
    let input = path.clone();
    let _cleanup = TempFile(path);

    let (mut width, mut height, fps, nb_frames) = probe_video(&input)?;
    if width == 0 || height == 0 {
        bail!("video has no usable video stream");
    }

    let mut filters = Vec::new();
    if width > MAX_SIDE || height > MAX_SIDE {
        let scale = MAX_SIDE as f64 / width.max(height) as f64;
        width = ((width as f64 * scale).round() as u32).max(1);
        height = ((height as f64 * scale).round() as u32).max(1);
        filters.push(format!("scale={width}:{height}"));
        warnings.push(format!(
            "{source}: video scaled down to {width}x{height} for playback"
        ));
    }

    let frame_bytes = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4)
        .max(1);
    let limit = (MAX_BYTES / frame_bytes).clamp(1, MAX_FRAMES);
    if let Some(n) = nb_frames {
        if n > limit {
            warnings.push(format!(
                "{source}: video has {n} frames; decoding the first {limit}"
            ));
        }
    }

    let mut cmd = std::process::Command::new("ffmpeg");
    cmd.arg("-v")
        .arg("error")
        .arg("-nostdin")
        .arg("-i")
        .arg(&input)
        .arg("-map")
        .arg("0:v:0")
        .arg("-an")
        .arg("-sn")
        .arg("-dn")
        .arg("-fps_mode")
        .arg("passthrough");
    if !filters.is_empty() {
        cmd.arg("-vf").arg(filters.join(","));
    }
    cmd.arg("-frames:v")
        .arg(limit.to_string())
        .arg("-f")
        .arg("rawvideo")
        .arg("-pix_fmt")
        .arg("rgba")
        .arg("-");

    let mut out = cmd.output().with_context(|| {
        "video assets need `ffmpeg` and `ffprobe` in PATH (install ffmpeg)".to_string()
    })?;
    // `-fps_mode` only exists in ffmpeg 5+; retry without it on older builds.
    if !out.status.success() && String::from_utf8_lossy(&out.stderr).contains("fps_mode") {
        let mut retry = std::process::Command::new("ffmpeg");
        retry
            .arg("-v")
            .arg("error")
            .arg("-nostdin")
            .arg("-i")
            .arg(&input)
            .arg("-map")
            .arg("0:v:0")
            .arg("-an")
            .arg("-sn")
            .arg("-dn");
        if !filters.is_empty() {
            retry.arg("-vf").arg(filters.join(","));
        }
        retry
            .arg("-frames:v")
            .arg(limit.to_string())
            .arg("-f")
            .arg("rawvideo")
            .arg("-pix_fmt")
            .arg("rgba")
            .arg("-");
        out = retry.output().with_context(|| {
            "video assets need `ffmpeg` and `ffprobe` in PATH (install ffmpeg)".to_string()
        })?;
    }
    if !out.status.success() {
        bail!("ffmpeg failed: {}", stderr_snippet(&out.stderr));
    }

    let delay = if fps > 0.1 {
        normalize_frame_delay_ms((1000.0 / fps).round() as u32)
    } else {
        33
    };

    let mut frames = Vec::new();
    for chunk in out.stdout.chunks_exact(frame_bytes) {
        frames.push(AssetFrame::from_rgba_downscaled(
            width,
            height,
            chunk.to_vec(),
            delay,
            FOXBAT_MAX_FRAME_SIDE,
        ));
    }
    if frames.is_empty() {
        bail!("ffmpeg produced no frames: {}", stderr_snippet(&out.stderr));
    }
    if out.stdout.len() % frame_bytes != 0 {
        warnings.push(format!("{source}: trailing partial video frame ignored"));
    }
    if frames.len() >= limit && nb_frames.map_or(true, |n| n > limit) {
        warnings.push(format!(
            "{source}: video playback capped at {} frames",
            frames.len()
        ));
    }
    Ok(frames)
}

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

static TEMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn probe_video(input: &Path) -> Result<(u32, u32, f64, Option<usize>)> {
    let out = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames",
            "-of",
            "json",
        ])
        .arg(input)
        .output()
        .with_context(|| "video assets need `ffprobe` in PATH (install ffmpeg)".to_string())?;
    if !out.status.success() {
        bail!("ffprobe failed: {}", stderr_snippet(&out.stderr));
    }
    let value: Value = serde_json::from_slice(&out.stdout).context("invalid ffprobe output")?;
    let stream = value
        .get("streams")
        .and_then(|s| s.get(0))
        .context("video stream not found")?;

    let width = stream.get("width").and_then(Value::as_u64).unwrap_or(0) as u32;
    let height = stream.get("height").and_then(Value::as_u64).unwrap_or(0) as u32;
    let fps = stream
        .get("avg_frame_rate")
        .and_then(Value::as_str)
        .and_then(parse_rate)
        .or_else(|| {
            stream
                .get("r_frame_rate")
                .and_then(Value::as_str)
                .and_then(parse_rate)
        })
        .unwrap_or(30.0);
    let nb_frames = stream
        .get("nb_frames")
        .and_then(Value::as_str)
        .and_then(|v| v.parse::<usize>().ok());
    Ok((width, height, fps, nb_frames))
}

fn parse_rate(value: &str) -> Option<f64> {
    match value.split_once('/') {
        Some((num, den)) => {
            let num: f64 = num.parse().ok()?;
            let den: f64 = den.parse().ok()?;
            (den > 0.0).then_some(num / den)
        }
        None => value.parse().ok(),
    }
}

fn stderr_snippet(stderr: &[u8]) -> String {
    let text = String::from_utf8_lossy(stderr);
    let text = text.trim();
    if text.is_empty() {
        return "no diagnostics".to_string();
    }
    let tail: String = {
        let count = text.chars().count();
        if count > 400 {
            text.chars().skip(count - 400).collect()
        } else {
            text.to_string()
        }
    };
    if text.chars().count() > 400 {
        format!("…{tail}")
    } else {
        tail
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_mapping_matches_reference() {
        assert_eq!(score_mode_from_str("ORB_HASH"), ScoreMode::AHash);
        assert_eq!(score_mode_from_str("SIFT_LIB"), ScoreMode::SiftLib);
        assert_eq!(score_mode_from_str("orb"), ScoreMode::AHash);
    }

    fn sheet_2x2() -> image::RgbaImage {
        // 4x4 sheet with four 2x2 cells, one solid colour each.
        let colors = [
            [255u8, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
        ];
        let mut raw = Vec::new();
        for y in 0..4 {
            for x in 0..4 {
                let cell = (y / 2) * 2 + (x / 2);
                raw.extend_from_slice(&colors[cell]);
            }
        }
        image::RgbaImage::from_raw(4, 4, raw).unwrap()
    }

    #[test]
    fn sprite_sheet_is_sliced_row_major() {
        let img = sheet_2x2();
        let cfg = SpriteSheet {
            frame_width: 2,
            frame_height: 2,
            ..Default::default()
        };
        let frames = slice_sprite_sheet(&img, &cfg).unwrap();
        assert_eq!(frames.len(), 4);
        assert_eq!((frames[0].w, frames[0].h), (2, 2));
        assert_eq!(&frames[0].decompress_rgba().unwrap()[0..4], &[255, 0, 0, 255]);
        assert_eq!(&frames[1].decompress_rgba().unwrap()[0..4], &[0, 255, 0, 255]);
        assert_eq!(&frames[2].decompress_rgba().unwrap()[0..4], &[0, 0, 255, 255]);
        assert_eq!(&frames[3].decompress_rgba().unwrap()[0..4], &[255, 255, 0, 255]);
    }

    #[test]
    fn sprite_sheet_start_frame_is_one_based() {
        let img = sheet_2x2();
        let cfg = SpriteSheet {
            frame_width: 2,
            frame_height: 2,
            count: Some(2),
            start_frame: 2,
            frame_time_ms: Some(42),
            ..Default::default()
        };
        let frames = slice_sprite_sheet(&img, &cfg).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(&frames[0].decompress_rgba().unwrap()[0..4], &[0, 255, 0, 255]);
        assert_eq!(&frames[1].decompress_rgba().unwrap()[0..4], &[0, 0, 255, 255]);
        assert_eq!(frames[0].delay_ms, 42);
    }

    #[test]
    fn sprite_config_accepts_editor_aliases() {
        let cfg: SpriteSheet = serde_json::from_str(
            r#"{
                "frame_width": 32, "frame_height": 48,
                "frame_count": 6, "frame_time": 80,
                "sheet_padding_left": 2, "sheet_padding_top": 4,
                "sheet_spacing_horizontal": 1, "sheet_spacing_vertical": 3,
                "start_frame": 2
            }"#,
        )
        .unwrap();
        assert_eq!((cfg.frame_width, cfg.frame_height), (32, 48));
        assert_eq!(cfg.count, Some(6));
        assert_eq!(cfg.frame_time_ms, Some(80));
        assert_eq!((cfg.padding_left, cfg.padding_top), (2, 4));
        assert_eq!((cfg.spacing_x, cfg.spacing_y), (1, 3));
        assert_eq!(cfg.start_frame, 2);
    }

    #[test]
    fn frame_rate_parsing() {
        assert!((parse_rate("30000/1001").unwrap() - 29.97).abs() < 0.01);
        assert_eq!(parse_rate("25"), Some(25.0));
        assert_eq!(parse_rate("0/0"), None);
        assert_eq!(parse_rate("garbage"), None);
    }

    #[test]
    fn sprite_config_lookup_handles_editor_keys() {
        let mut map = HashMap::new();
        map.insert(
            "assets/hero.pngstatic".to_string(),
            SpriteSheet {
                frame_width: 16,
                frame_height: 24,
                ..Default::default()
            },
        );
        // Exact path and the editor's `<path><state>` key both resolve.
        for asset in ["assets/hero.png", "C:\\packs\\hero.png"] {
            let cfg = lookup_sprite(&map, asset, asset).expect("sprite config");
            assert_eq!((cfg.frame_width, cfg.frame_height), (16, 24));
        }
    }

    #[test]
    fn video_extensions_are_recognised() {
        for name in ["a.mp4", "b.WEBM", "c.mov", "d.mkv", "e.avi"] {
            assert!(is_video_ext(&name.to_ascii_lowercase()), "{name}");
        }
        assert!(!is_video_ext("a.png"));
    }

    // --- archive / folder / assets-source loading -------------------------

    fn tmp_dir(tag: &str) -> PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("anima-test-{tag}-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn png_bytes() -> Vec<u8> {
        let img = image::RgbaImage::from_pixel(4, 4, image::Rgba([10, 200, 30, 255]));
        let mut out = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut out, image::ImageFormat::Png)
            .unwrap();
        out.into_inner()
    }

    fn tiny_pack(asset: &str) -> Vec<u8> {
        format!(
            r#"{{"id":"t","name":"T","animations":[{{"id":"a","name":"A","asset_path":{asset:?},"start_visible":true,"actions":[]}}]}}"#
        )
        .into_bytes()
    }

    fn write_zip(path: &Path, entries: &[(&str, Vec<u8>)]) {
        use std::io::Write as _;
        let file = File::create(path).unwrap();
        let mut zip = zip::ZipWriter::new(file);
        let options = zip::write::SimpleFileOptions::default();
        for (name, bytes) in entries {
            zip.start_file(*name, options).unwrap();
            zip.write_all(bytes).unwrap();
        }
        zip.finish().unwrap();
    }

    fn apng_bytes() -> Vec<u8> {
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, 2, 2);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_animated(2, 0).unwrap();
        encoder.set_frame_delay(1, 10).unwrap();
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&[255, 0, 0, 255].repeat(4)).unwrap();
        writer.set_frame_delay(1, 20).unwrap();
        writer.write_image_data(&[0, 0, 255, 255].repeat(4)).unwrap();
        writer.finish().unwrap();
        out
    }

    #[test]
    fn loads_apng_named_as_png_in_pack() {
        let dir = tmp_dir("apng-pack");
        let zip_path = dir.join("apng.mdaa");
        write_zip(
            &zip_path,
            &[
                ("pack.json", tiny_pack("assets/animated.png")),
                ("assets/animated.png", apng_bytes()),
            ],
        );

        let raw = load_pack(&zip_path, None).unwrap();
        let asset = raw.assets[0].as_ref().expect("APNG asset should decode");
        assert_eq!(asset.frames.len(), 2);
        assert_eq!(asset.frames[0].delay_ms, 100);
        assert_eq!(asset.frames[1].delay_ms, 50);
        assert_eq!(&asset.frames[0].decompress_rgba().unwrap()[0..4], &[255, 0, 0, 255]);
        assert_eq!(&asset.frames[1].decompress_rgba().unwrap()[0..4], &[0, 0, 255, 255]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loads_standalone_apng_and_animated_png_directly_as_pack() {
        let dir = tmp_dir("standalone-apng");
        let apng_path = dir.join("workshop_pet.apng");
        let anim_png_path = dir.join("workshop_pet.png");
        let static_png_path = dir.join("static.png");

        let mut anim_bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut anim_bytes, 3, 2);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_animated(2, 0).unwrap();
            encoder.set_frame_delay(1, 10).unwrap();
            let mut writer = encoder.write_header().unwrap();
            writer
                .write_image_data(&[10, 20, 30, 128].repeat(6))
                .unwrap();
            writer.set_frame_delay(1, 20).unwrap();
            writer
                .write_image_data(&[40, 50, 60, 255].repeat(6))
                .unwrap();
            writer.finish().unwrap();
        }
        std::fs::write(&apng_path, &anim_bytes).unwrap();
        std::fs::write(&anim_png_path, &anim_bytes).unwrap();
        std::fs::write(&static_png_path, png_bytes()).unwrap();

        for p in [&apng_path, &anim_png_path] {
            let raw = load_pack(p, None).expect("standalone APNG should load as pack");
            assert_eq!(raw.pack.name, "workshop_pet");
            assert_eq!(raw.pack.animations.len(), 1);
            assert!(raw.pack.animations[0].start_visible);
            assert!(raw.pack.animations[0].interactive);
            assert!(raw.pack.animations[0].draggable);
            let asset = raw.assets[0].as_ref().expect("decoded APNG asset");
            assert_eq!(asset.frames.len(), 2);
            assert_eq!((asset.frames[0].w, asset.frames[0].h), (3, 2));
            assert_eq!(asset.frames[0].delay_ms, 100);
            assert_eq!(asset.frames[1].delay_ms, 50);
            assert_eq!(&asset.frames[0].decompress_rgba().unwrap()[0..4], &[10, 20, 30, 128]);
            assert_eq!(&asset.frames[1].decompress_rgba().unwrap()[0..4], &[40, 50, 60, 255]);
        }

        assert!(
            load_pack(&static_png_path, None).is_err(),
            "static PNG without acTL should not load directly as an APNG pack"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loads_unpacked_directory_pack() {
        let dir = tmp_dir("dir-pack");
        std::fs::write(dir.join("pack.json"), tiny_pack("assets/hero.png")).unwrap();
        std::fs::create_dir_all(dir.join("assets")).unwrap();
        std::fs::write(dir.join("assets/hero.png"), png_bytes()).unwrap();

        let raw = load_pack(&dir, None).unwrap();
        assert!(
            raw.assets[0].is_some(),
            "asset should decode: {:?}",
            raw.warnings
        );
        assert_eq!(raw.assets[0].as_ref().unwrap().frames.len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn loads_zip_with_wrapper_directory() {
        let dir = tmp_dir("wrapped-zip");
        let zip_path = dir.join("wrapped.zip");
        write_zip(
            &zip_path,
            &[
                ("MyPack/pack.json", tiny_pack("assets/hero.png")),
                ("MyPack/assets/hero.png", png_bytes()),
            ],
        );

        let raw = load_pack(&zip_path, None).unwrap();
        assert!(
            raw.assets[0].is_some(),
            "nested pack.json should be found: {:?}",
            raw.warnings
        );
        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn extra_assets_archive_resolves_nested_asset() {
        let dir = tmp_dir("extra-zip");
        let pack_path = dir.join("pack.zip");
        let assets_path = dir.join("assets.zip");
        // The pack keeps a Windows path, so the asset must come from the
        // assets archive and be matched by file name inside a nested folder.
        write_zip(
            &pack_path,
            &[("pack.json", tiny_pack(r"C:\Users\luisc\Downloads\hero.png"))],
        );
        write_zip(&assets_path, &[("art/pool/hero.png", png_bytes())]);

        let raw = load_pack(&pack_path, Some(&assets_path)).unwrap();
        assert!(
            raw.assets[0].is_some(),
            "asset should resolve from the assets archive: {:?}",
            raw.warnings
        );
        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn extra_assets_directory_resolves_nested_asset() {
        let dir = tmp_dir("extra-dir");
        let pack_path = dir.join("pack.zip");
        write_zip(&pack_path, &[("pack.json", tiny_pack("assets/hero.png"))]);

        let assets = dir.join("assets-dir");
        std::fs::create_dir_all(assets.join("nested/deep")).unwrap();
        std::fs::write(assets.join("nested/deep/hero.png"), png_bytes()).unwrap();

        let raw = load_pack(&pack_path, Some(&assets)).unwrap();
        assert!(
            raw.assets[0].is_some(),
            "asset should resolve from the assets folder: {:?}",
            raw.warnings
        );
        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn single_file_can_be_an_assets_source() {
        let dir = tmp_dir("single-asset");
        let pack_path = dir.join("pack.zip");
        write_zip(
            &pack_path,
            &[("pack.json", tiny_pack(r"C:\packs\hero.png"))],
        );
        let asset = dir.join("hero.png");
        std::fs::write(&asset, png_bytes()).unwrap();

        let raw = load_pack(&pack_path, Some(&asset)).unwrap();
        assert!(
            raw.assets[0].is_some(),
            "single-file asset source should resolve: {:?}",
            raw.warnings
        );
        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn safe_path_resolution_rejects_escapes() {
        let dir = tmp_dir("safe-path");
        std::fs::create_dir_all(dir.join("assets")).unwrap();
        std::fs::write(dir.join("assets/hero.png"), png_bytes()).unwrap();

        let inside = resolve_safe_asset_path(&dir, "assets/hero.png").unwrap();
        assert_eq!(inside, dir.canonicalize().unwrap().join("assets/hero.png"));
        assert_eq!(
            sanitize_relative_path("assets\\hero.png").unwrap(),
            "assets/hero.png"
        );

        for bad in [
            "../evil.png",
            "/etc/passwd",
            "C:\\Windows\\evil.png",
            "http://example.com/evil.png",
            "file:///etc/passwd",
            "\\\\server\\share\\evil.png",
            "assets/../../evil.png",
            "",
        ] {
            assert!(
                resolve_safe_asset_path(&dir, bad).is_err(),
                "should reject {bad:?}"
            );
        }

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc", dir.join("escape")).unwrap();
            assert!(
                resolve_safe_asset_path(&dir, "escape/passwd").is_err(),
                "symlinks must not escape the pack root"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn zip_slip_entries_are_ignored() {
        let dir = tmp_dir("zip-slip");
        let zip_path = dir.join("slip.zip");
        write_zip(
            &zip_path,
            &[
                ("pack.json", tiny_pack("assets/hero.png")),
                ("assets/hero.png", png_bytes()),
                ("../evil.png", b"evil".to_vec()),
                ("a/../../evil2.png", b"evil".to_vec()),
            ],
        );

        let raw = load_pack(&zip_path, None).unwrap();
        assert!(raw.assets[0].is_some(), "{:?}", raw.warnings);
        assert!(
            raw.warnings
                .iter()
                .any(|w| w.contains("archive entry ignored")),
            "expected a security warning: {:?}",
            raw.warnings
        );
        assert!(!dir.parent().unwrap().join("evil.png").exists());
        assert!(!dir.parent().unwrap().join("evil2.png").exists());

        let src = Source::open(&zip_path).unwrap();
        assert!(src.names.iter().all(|name| !name.contains("evil")));
        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn absolute_asset_paths_are_not_read_from_disk() {
        let dir = tmp_dir("absolute-asset");
        let zip_path = dir.join("pack.zip");
        write_zip(&zip_path, &[("pack.json", tiny_pack("/etc/passwd"))]);

        let raw = load_pack(&zip_path, None).unwrap();
        assert!(raw.assets[0].is_none());
        assert!(
            raw.warnings.iter().any(|w| w.contains("asset not found")),
            "absolute paths must not be read: {:?}",
            raw.warnings
        );
        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn legacy_config_files_are_not_executed() {
        let dir = tmp_dir("legacy-config");
        let zip_path = dir.join("legacy.zip");
        let marker = dir.join("owned.txt");
        let payload = format!("__import__('os').system('touch {}')", marker.display());
        write_zip(
            &zip_path,
            &[
                ("pack.json", tiny_pack("assets/hero.png")),
                ("assets/hero.png", png_bytes()),
                ("new.Mintera", payload.clone().into_bytes()),
                (
                    "actions.mddo",
                    format!("[1, \"x\", \"{payload}\"]\n").into_bytes(),
                ),
            ],
        );

        let raw = load_pack(&zip_path, None).unwrap();
        assert!(!marker.exists(), "legacy config code must never execute");
        assert!(
            raw.warnings
                .iter()
                .any(|w| w.contains("unsafe/invalid config ignored")),
            "malicious configs should be reported: {:?}",
            raw.warnings
        );
        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn huge_sprite_count_is_capped() {
        let img = sheet_2x2();
        let cfg = SpriteSheet {
            frame_width: 2,
            frame_height: 2,
            count: Some(u32::MAX),
            ..Default::default()
        };
        let frames = slice_sprite_sheet(&img, &cfg).unwrap();
        assert_eq!(frames.len(), 4);
    }

    #[test]
    fn unsafe_archive_paths_are_rejected() {
        assert_eq!(
            sanitize_relative_path("assets/hero.png").ok(),
            Some("assets/hero.png".to_string())
        );
        assert_eq!(
            sanitize_relative_path("a\\b.png").ok(),
            Some("a/b.png".to_string())
        );
        assert_eq!(
            sanitize_relative_path("./a//b.png").ok(),
            Some("a/b.png".to_string())
        );
        assert!(sanitize_relative_path("../evil.png").is_err());
        assert!(sanitize_relative_path("a/../../evil.png").is_err());
        assert!(sanitize_relative_path("/etc/passwd").is_err());
        assert!(sanitize_relative_path("C:/Windows/evil.png").is_err());
        assert!(sanitize_relative_path("\\\\server\\share\\x.png").is_err());
    }
}
