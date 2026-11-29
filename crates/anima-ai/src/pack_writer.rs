//! Direct `.mdaa` archive / folder pack writer so AI-processed assets
//! (`Animated WebP` or `WebM VP9`) can be injected straight into existing packs
//! or assembled into new interactive `.mdaa` companion packs.

use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use serde_json::Value;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

#[derive(Debug, Clone)]
pub struct PackAssetInsert {
    /// Entry path inside the `.mdaa` (e.g. `"assets/pet.webp"`).
    pub entry_path: String,
    /// Optional track index in `pack.json::animations` to update (`None` appends a new track).
    pub replace_track_index: Option<usize>,
    /// Display name when appending a new track.
    pub track_name: String,
    pub interactive: bool,
    pub draggable: bool,
    pub start_visible: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct ChromaKeyPatch {
    pub enabled: bool,
    pub color: [f32; 3],
    pub similarity: f32,
    pub smoothness: f32,
    pub despill: f32,
}

/// Normalize and validate an archive entry path.
///
/// Rejects absolute paths, `..` traversal, drive letters / NTFS streams, UNC
/// paths, URL schemes and control characters, so callers can never write a
/// Zip Slip name into an `.mdaa` archive or outside an unpacked pack folder.
pub fn sanitize_entry_path(entry_path: &str) -> Result<String> {
    if entry_path.trim().is_empty() {
        return Err(anyhow!("asset entry path cannot be empty"));
    }
    if entry_path.contains('\0') || entry_path.chars().any(|c| c.is_control()) {
        return Err(anyhow!("asset entry path contains control characters"));
    }
    let lower = entry_path.to_ascii_lowercase();
    if lower.contains("://")
        || lower.starts_with("file:")
        || lower.starts_with("http:")
        || lower.starts_with("https:")
        || lower.starts_with("ftp:")
        || lower.starts_with("data:")
    {
        return Err(anyhow!("URLs are not valid asset entry paths"));
    }

    let normalized = entry_path.replace('\\', "/");
    if normalized.starts_with('/') {
        return Err(anyhow!("absolute asset entry paths are not allowed"));
    }
    let mut parts = Vec::new();
    for part in normalized.split('/') {
        match part {
            "" | "." => continue,
            ".." => return Err(anyhow!("asset entry path may not contain '..'")),
            _ => {
                if part.contains(':') {
                    return Err(anyhow!(
                        "asset entry path may not contain drive letters or alternate data streams"
                    ));
                }
                parts.push(part);
            }
        }
    }
    if parts.is_empty() {
        return Err(anyhow!("asset entry path must name a file"));
    }
    Ok(parts.join("/"))
}

/// Write `asset_bytes` into a `.mdaa` / `.zip` archive or unpacked pack folder
/// and update its `pack.json` atomically.
pub fn save_asset_into_mdaa(
    pack_path: &Path,
    spec: &PackAssetInsert,
    asset_bytes: &[u8],
) -> Result<PathBuf> {
    let normalized_entry = sanitize_entry_path(&spec.entry_path)?;

    mutate_pack(pack_path, Some((&normalized_entry, asset_bytes)), |root| {
        update_pack_json_value(root, &normalized_entry, spec)
    })
}

/// Persist or clear a track's real-time `chroma_key` settings inside an existing
/// `.mdaa` / `.zip` archive or unpacked pack folder.
pub fn save_track_chroma_key_into_mdaa(
    pack_path: &Path,
    track_index: usize,
    patch: Option<&ChromaKeyPatch>,
) -> Result<PathBuf> {
    if !pack_path.exists() {
        return Err(anyhow!("pack path does not exist: {}", pack_path.display()));
    }
    mutate_pack(pack_path, None, |root| {
        let anims = root
            .as_object_mut()
            .ok_or_else(|| anyhow!("pack.json root must be a JSON object"))?
            .get_mut("animations")
            .and_then(|v| v.as_array_mut())
            .ok_or_else(|| anyhow!("pack.json has no animations array"))?;
        let track = anims
            .get_mut(track_index)
            .and_then(|t| t.as_object_mut())
            .ok_or_else(|| anyhow!("track index {track_index} out of bounds"))?;
        match patch {
            Some(ck) => {
                track.insert(
                    "chroma_key".to_string(),
                    serde_json::json!({
                        "enabled": ck.enabled,
                        "color": ck.color,
                        "similarity": ck.similarity,
                        "smoothness": ck.smoothness,
                        "despill": ck.despill,
                    }),
                );
            }
            None => {
                track.remove("chroma_key");
            }
        }
        Ok(())
    })
}

fn mutate_pack<F>(
    pack_path: &Path,
    asset_write: Option<(&str, &[u8])>,
    mutate: F,
) -> Result<PathBuf>
where
    F: FnOnce(&mut Value) -> Result<()>,
{
    if pack_path.is_dir() {
        return mutate_dir(pack_path, asset_write, mutate);
    }
    if pack_path.exists() {
        return mutate_existing_zip(pack_path, asset_write, mutate);
    }
    let Some((entry, bytes)) = asset_write else {
        return Err(anyhow!("pack does not exist: {}", pack_path.display()));
    };
    create_new_zip_pack(pack_path, entry, bytes, mutate)
}

fn mutate_dir<F>(dir: &Path, asset_write: Option<(&str, &[u8])>, mutate: F) -> Result<PathBuf>
where
    F: FnOnce(&mut Value) -> Result<()>,
{
    let pack_json_path = find_pack_json_in_dir(dir).unwrap_or_else(|| dir.join("pack.json"));
    let base_dir = pack_json_path.parent().unwrap_or(dir);
    if let Some((entry, asset_bytes)) = asset_write {
        let entry = sanitize_entry_path(entry)?;
        let target = base_dir.join(&entry);
        let canonical_base = base_dir
            .canonicalize()
            .with_context(|| format!("resolve pack root {}", base_dir.display()))?;
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
            let canonical_parent = parent
                .canonicalize()
                .with_context(|| format!("resolve asset folder {}", parent.display()))?;
            if !canonical_parent.starts_with(&canonical_base) {
                return Err(anyhow!(
                    "asset entry {entry:?} escapes the pack root {}",
                    base_dir.display()
                ));
            }
        }
        if target
            .symlink_metadata()
            .map(|meta| meta.file_type().is_symlink())
            .unwrap_or(false)
        {
            return Err(anyhow!(
                "refusing to write through symlink {}",
                target.display()
            ));
        }
        std::fs::write(&target, asset_bytes)
            .with_context(|| format!("write {}", target.display()))?;
    }

    let mut root: Value = if pack_json_path.is_file() {
        serde_json::from_slice(&std::fs::read(&pack_json_path)?)?
    } else {
        default_pack_json(
            dir.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Anima AI Pack"),
        )
    };
    mutate(&mut root)?;
    std::fs::write(&pack_json_path, serde_json::to_vec_pretty(&root)?)?;
    Ok(dir.to_path_buf())
}

fn mutate_existing_zip<F>(
    zip_path: &Path,
    asset_write: Option<(&str, &[u8])>,
    mutate: F,
) -> Result<PathBuf>
where
    F: FnOnce(&mut Value) -> Result<()>,
{
    let existing_bytes =
        std::fs::read(zip_path).with_context(|| format!("read {}", zip_path.display()))?;
    let mut reader = ZipArchive::new(std::io::Cursor::new(&existing_bytes))?;

    // Find wrapper prefix if pack.json lives inside a single folder (e.g. `MyPack/pack.json`).
    // Keep the raw archive name for `by_name` and the enclosed/sanitized name
    // for everything written back out.
    let mut pack_entry: Option<(String, String)> = None;
    for i in 0..reader.len() {
        let (raw, safe) = {
            let entry = reader.by_index(i)?;
            let raw = entry.name()?.to_string();
            let Some(enclosed) = entry.enclosed_name() else {
                continue;
            };
            (raw, enclosed.to_string_lossy().replace('\\', "/"))
        };
        if safe == "pack.json" || safe.ends_with("/pack.json") {
            let pick = pack_entry
                .as_ref()
                .map(|(_, current)| safe.len() < current.len())
                .unwrap_or(true);
            if pick {
                pack_entry = Some((raw, safe));
            }
        }
    }

    let pack_entry_name = pack_entry.as_ref().map(|(_, safe)| safe.clone());
    let pack_entry_raw = pack_entry.as_ref().map(|(raw, _)| raw.clone());
    let prefix = pack_entry_name
        .as_deref()
        .and_then(|p| p.strip_suffix("pack.json"))
        .unwrap_or("");
    let full_pack_json = format!("{prefix}pack.json");
    let full_asset_entry = asset_write.map(|(entry, _)| format!("{prefix}{entry}"));

    let mut pack_json_val = if let Some(ref raw) = pack_entry_raw {
        let mut f = reader.by_name(raw)?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)?;
        serde_json::from_slice::<Value>(&buf)?
    } else {
        default_pack_json(
            zip_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Anima AI Pack"),
        )
    };
    mutate(&mut pack_json_val)?;
    let updated_pack_bytes = serde_json::to_vec_pretty(&pack_json_val)?;

    let tmp_path = zip_path.with_extension("mdaa.tmp");
    {
        let out_file = File::create(&tmp_path)?;
        let mut writer = ZipWriter::new(out_file);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        let mut written = HashSet::new();

        for i in 0..reader.len() {
            let mut src = reader.by_index(i)?;
            let Some(enclosed) = src.enclosed_name() else {
                // Never copy an unsafe name into the rewritten archive.
                continue;
            };
            if src.is_dir() {
                continue;
            }
            let name = enclosed.to_string_lossy().replace('\\', "/");
            if name == full_pack_json || full_asset_entry.as_deref() == Some(name.as_str()) {
                continue;
            }
            if !written.insert(name.clone()) {
                continue;
            }
            let mut buf = Vec::new();
            src.read_to_end(&mut buf)?;
            writer.start_file(&name, opts)?;
            writer.write_all(&buf)?;
        }

        if let (Some(full_entry), Some((_, asset_bytes))) = (full_asset_entry, asset_write) {
            writer.start_file(&full_entry, opts)?;
            writer.write_all(asset_bytes)?;
        }

        writer.start_file(&full_pack_json, opts)?;
        writer.write_all(&updated_pack_bytes)?;
        writer.finish()?;
    }

    std::fs::rename(&tmp_path, zip_path)?;
    Ok(zip_path.to_path_buf())
}

fn create_new_zip_pack<F>(
    zip_path: &Path,
    entry: &str,
    asset_bytes: &[u8],
    mutate: F,
) -> Result<PathBuf>
where
    F: FnOnce(&mut Value) -> Result<()>,
{
    let entry = sanitize_entry_path(entry)?;
    if let Some(parent) = zip_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut pack_json_val = default_pack_json(
        zip_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Anima AI Pack"),
    );
    mutate(&mut pack_json_val)?;
    let pack_bytes = serde_json::to_vec_pretty(&pack_json_val)?;

    let out_file = File::create(zip_path)?;
    let mut writer = ZipWriter::new(out_file);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    writer.start_file(entry.as_str(), opts)?;
    writer.write_all(asset_bytes)?;
    writer.start_file("pack.json", opts)?;
    writer.write_all(&pack_bytes)?;
    writer.finish()?;
    Ok(zip_path.to_path_buf())
}

fn update_pack_json_value(
    root: &mut Value,
    asset_entry: &str,
    spec: &PackAssetInsert,
) -> Result<()> {
    let obj = root
        .as_object_mut()
        .ok_or_else(|| anyhow!("pack.json root must be a JSON object"))?;
    let anims = obj
        .entry("animations")
        .or_insert_with(|| Value::Array(Vec::new()))
        .as_array_mut()
        .ok_or_else(|| anyhow!("pack.json animations must be an array"))?;

    if let Some(idx) = spec.replace_track_index {
        if let Some(track) = anims.get_mut(idx).and_then(|t| t.as_object_mut()) {
            track.insert(
                "asset_path".to_string(),
                Value::String(asset_entry.to_string()),
            );
            track.insert("interactive".to_string(), Value::Bool(spec.interactive));
            track.insert("draggable".to_string(), Value::Bool(spec.draggable));
            return Ok(());
        }
    }

    let id = format!("ai_track_{}", anims.len());
    let name = if spec.track_name.trim().is_empty() {
        id.clone()
    } else {
        spec.track_name.clone()
    };
    anims.push(serde_json::json!({
        "id": id,
        "name": name,
        "asset_path": asset_entry,
        "start_visible": spec.start_visible,
        "interactive": spec.interactive,
        "draggable": spec.draggable,
        "actions": []
    }));
    Ok(())
}

fn default_pack_json(name: &str) -> Value {
    serde_json::json!({
        "id": name.to_ascii_lowercase().replace(' ', "-"),
        "name": name,
        "regions": [],
        "event": { "fps": 30.0, "frame_count": 0, "start_index": 0 },
        "match": {},
        "animations": []
    })
}

fn find_pack_json_in_dir(dir: &Path) -> Option<PathBuf> {
    let direct = dir.join("pack.json");
    if direct.is_file() {
        return Some(direct);
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path().join("pack.json");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_asset_entry_paths() {
        for bad in [
            "../evil.webp",
            "/etc/passwd",
            "C:\\Windows\\evil.webp",
            "http://example.com/evil.webp",
            "file:///etc/passwd",
            "\\\\server\\share\\evil.webp",
            "assets/../../evil.webp",
            "",
        ] {
            assert!(sanitize_entry_path(bad).is_err(), "should reject {bad:?}");
        }
        assert_eq!(
            sanitize_entry_path("assets\\hero.webp").unwrap(),
            "assets/hero.webp"
        );
    }

    #[test]
    fn rewriting_archive_drops_zip_slip_entries() {
        let tmp =
            std::env::temp_dir().join(format!("anima-ai-zipslip-{}.mdaa", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        {
            let file = File::create(&tmp).unwrap();
            let mut zip = ZipWriter::new(file);
            let opts = SimpleFileOptions::default();
            for (name, bytes) in [
                ("pack.json", b"{}".as_slice()),
                ("../evil.bin", b"evil".as_slice()),
            ] {
                zip.start_file(name, opts).unwrap();
                zip.write_all(bytes).unwrap();
            }
            zip.finish().unwrap();
        }

        let spec = PackAssetInsert {
            entry_path: "assets/hero.webp".to_string(),
            replace_track_index: None,
            track_name: "Hero".to_string(),
            interactive: false,
            draggable: false,
            start_visible: true,
        };
        save_asset_into_mdaa(&tmp, &spec, b"RIFFsafe").expect("rewrite pack");

        let file = File::open(&tmp).unwrap();
        let mut zip = ZipArchive::new(file).unwrap();
        assert!(zip.by_name("../evil.bin").is_err());
        assert!(zip.by_name("assets/hero.webp").is_ok());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn creates_and_updates_mdaa_archive_preserving_other_entries() {
        let tmp = std::env::temp_dir().join(format!("anima-ai-pack-{}.mdaa", std::process::id()));
        let _ = std::fs::remove_file(&tmp);

        let spec = PackAssetInsert {
            entry_path: "assets/mascot.webp".to_string(),
            replace_track_index: None,
            track_name: "Mascot".to_string(),
            interactive: true,
            draggable: true,
            start_visible: true,
        };
        save_asset_into_mdaa(&tmp, &spec, b"RIFFdemo").expect("create mdaa");

        let spec2 = PackAssetInsert {
            entry_path: "assets/mascot_v2.webp".to_string(),
            replace_track_index: Some(0),
            track_name: "Mascot".to_string(),
            interactive: true,
            draggable: false,
            start_visible: true,
        };
        save_asset_into_mdaa(&tmp, &spec2, b"RIFFv2").expect("update mdaa");

        let file = File::open(&tmp).unwrap();
        let mut zip = ZipArchive::new(file).unwrap();
        let mut pj = String::new();
        zip.by_name("pack.json")
            .unwrap()
            .read_to_string(&mut pj)
            .unwrap();
        let v: Value = serde_json::from_str(&pj).unwrap();
        assert_eq!(v["animations"][0]["asset_path"], "assets/mascot_v2.webp");
        assert_eq!(v["animations"][0]["interactive"], true);

        let mut asset = Vec::new();
        zip.by_name("assets/mascot_v2.webp")
            .unwrap()
            .read_to_end(&mut asset)
            .unwrap();
        assert_eq!(asset, b"RIFFv2");

        save_track_chroma_key_into_mdaa(
            &tmp,
            0,
            Some(&ChromaKeyPatch {
                enabled: true,
                color: [0.0, 0.9, 0.1],
                similarity: 0.3,
                smoothness: 0.15,
                despill: 0.7,
            }),
        )
        .expect("save chroma key");

        let file2 = File::open(&tmp).unwrap();
        let mut zip2 = ZipArchive::new(file2).unwrap();
        let mut pj2 = String::new();
        zip2.by_name("pack.json")
            .unwrap()
            .read_to_string(&mut pj2)
            .unwrap();
        let v2: Value = serde_json::from_str(&pj2).unwrap();
        assert_eq!(v2["animations"][0]["chroma_key"]["enabled"], true);
        assert_eq!(v2["animations"][0]["asset_path"], "assets/mascot_v2.webp");
        let _ = std::fs::remove_file(&tmp);
    }
}
