//! Persistent scene / overlay object list (`scene_state.json`).
//!
//! Stores every loaded [`OverlayInstance`] (both active and hidden) so
//! `anima-runner` restores positions, scales, pause states, click-through
//! flags, and z-ordering across restarts.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::i18n::Lang;
use crate::settings::config_dir;

fn default_speed() -> f32 {
    1.0
}

/// Sprite-sheet slicing parameters saved for objects imported from a static image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpriteSheetParams {
    pub cols: u32,
    pub rows: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_count: Option<usize>,
    pub frame_delay_ms: u32,
}

/// One pack/character placed on the desktop overlay scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OverlayInstance {
    pub id: String,
    pub name: String,
    pub pack_path: PathBuf,
    pub enabled: bool,
    pub paused: bool,
    pub position: [f32; 2],
    pub scale: f32,
    #[serde(default = "default_speed")]
    pub speed: f32,
    pub click_through: bool,
    pub z_order: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sprite_sheet: Option<SpriteSheetParams>,
}

impl Default for OverlayInstance {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            pack_path: PathBuf::new(),
            enabled: true,
            paused: false,
            position: [960.0, 540.0],
            scale: 1.0,
            speed: default_speed(),
            click_through: false,
            z_order: 0,
            sprite_sheet: None,
        }
    }
}

/// Persisted list of overlay objects on the scene.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SceneState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lang: Option<Lang>,
    pub objects: Vec<OverlayInstance>,
}

impl SceneState {
    /// Path to `scene_state.json`.
    pub fn path() -> PathBuf {
        scene_state_path()
    }

    /// Best-effort load from `scene_state.json` (returns empty state if missing/corrupt).
    pub fn load() -> Self {
        Self::load_from(&scene_state_path())
    }

    pub fn load_from(path: &Path) -> Self {
        let Ok(bytes) = std::fs::read(path) else {
            return Self::default();
        };
        serde_json::from_slice(&bytes).unwrap_or_else(|err| {
            eprintln!("scene_state: ignoring {}: {err}", path.display());
            Self::default()
        })
    }

    /// Best-effort save to `scene_state.json`.
    pub fn save(&self) {
        self.save_to(&scene_state_path());
    }

    pub fn save_to(&self, path: &Path) {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match serde_json::to_vec_pretty(self) {
            Ok(bytes) => {
                if let Err(err) = std::fs::write(path, bytes) {
                    eprintln!("scene_state: cannot write {}: {err}", path.display());
                }
            }
            Err(err) => eprintln!("scene_state: cannot serialize: {err}"),
        }
    }

    /// Generate a unique instance ID for a newly added pack.
    pub fn next_id(&self, base_name: &str) -> String {
        let slug: String = base_name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '-'
                }
            })
            .collect();
        let prefix = slug.trim_matches('-');
        let prefix = if prefix.is_empty() { "obj" } else { prefix };
        let mut idx = 1usize;
        loop {
            let candidate = format!("{prefix}-{idx}");
            if !self.objects.iter().any(|o| o.id == candidate) {
                return candidate;
            }
            idx += 1;
        }
    }

    /// Next `z_order` above all existing objects.
    pub fn next_z_order(&self) -> i32 {
        self.objects
            .iter()
            .map(|o| o.z_order)
            .max()
            .map_or(0, |z| z.saturating_add(1))
    }
}

pub fn scene_state_path() -> PathBuf {
    match config_dir() {
        Some(dir) => dir.join("scene_state.json"),
        None => PathBuf::from("scene_state.json"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_state_round_trips_active_and_disabled_objects() {
        let dir = std::env::temp_dir().join(format!("anima-scene-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("scene_state.json");

        let state = SceneState {
            lang: Some(Lang::Ru),
            objects: vec![
                OverlayInstance {
                    id: "pet-1".to_string(),
                    name: "Shimeji".to_string(),
                    pack_path: PathBuf::from("/tmp/shimeji.mdaa"),
                    enabled: true,
                    paused: false,
                    position: [420.5, 310.0],
                    scale: 1.25,
                    speed: 1.75,
                    click_through: false,
                    z_order: 2,
                    sprite_sheet: Some(SpriteSheetParams {
                        cols: 2,
                        rows: 2,
                        frame_count: Some(3),
                        frame_delay_ms: 80,
                    }),
                },
                OverlayInstance {
                    id: "pet-2".to_string(),
                    name: "Hidden Companion".to_string(),
                    pack_path: PathBuf::from("/tmp/hidden.mdaa"),
                    enabled: false,
                    paused: true,
                    position: [1280.0, 720.0],
                    scale: 0.75,
                    speed: 0.5,
                    click_through: true,
                    z_order: -1,
                    sprite_sheet: None,
                },
            ],
        };

        state.save_to(&path);
        let loaded = SceneState::load_from(&path);
        assert_eq!(loaded, state);
        assert_eq!(loaded.next_id("Shimeji"), "shimeji-1");
        assert_eq!(loaded.next_z_order(), 3);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scene_state_defaults_missing_speed_to_one() {
        let json = r#"{
            "objects": [
                {
                    "id": "legacy-1",
                    "name": "Legacy",
                    "pack_path": "/tmp/legacy.mdaa",
                    "enabled": true,
                    "paused": false,
                    "position": [100.0, 200.0],
                    "scale": 1.0,
                    "click_through": false,
                    "z_order": 0
                }
            ]
        }"#;
        let loaded: SceneState = serde_json::from_str(json).expect("valid legacy JSON");
        assert_eq!(loaded.objects.len(), 1);
        assert_eq!(loaded.objects[0].speed, 1.0);
    }
}
