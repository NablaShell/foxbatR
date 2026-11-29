//! Small JSON settings store (`~/.config/anima-runner/settings.json`).
//!
//! Everything is best-effort: a corrupt or unwritable settings file must never
//! prevent the runner from starting.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Last opened pack (`.mdaa`/`.zip` or an unpacked folder); loaded
    /// automatically on the next start.
    pub last_pack: Option<String>,

    /// Optional extra assets archive/folder used to resolve missing assets.
    pub last_assets: Option<String>,

    /// `None` → use the value stored in the pack / meta.
    pub threshold_override: Option<f32>,
    pub speed_override: Option<f32>,
    pub anim_speed_override: Option<f32>,

    /// "pack" | "ahash" | "enhanced" | "sift"
    pub matcher: String,

    pub audio_enabled: bool,
    pub master_volume: f32,

    pub overlay_enabled: bool,
    pub overlay_opacity: f32,
    pub overlay_scale: f32,
    pub show_region_boxes: bool,

    /// Wayland layer-shell depth: `"overlay"` or `"top"`.
    pub overlay_layer: String,
    /// Allow mouse interaction (hover/click/drag) on opaque sprite pixels.
    pub interactive_overlay: bool,
    /// Throttle/pause overlay rendering when static or occluded.
    pub power_save_when_occluded: bool,

    /// Capture tick rate (Hz).
    pub capture_hz: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            last_pack: None,
            last_assets: None,
            threshold_override: None,
            speed_override: None,
            anim_speed_override: None,
            matcher: "pack".to_string(),
            audio_enabled: true,
            master_volume: 0.9,
            overlay_enabled: false,
            overlay_opacity: 1.0,
            overlay_scale: 1.0,
            show_region_boxes: false,
            overlay_layer: "overlay".to_string(),
            interactive_overlay: false,
            power_save_when_occluded: true,
            capture_hz: 25.0,
        }
    }
}

impl Settings {
    pub fn load() -> Self {
        let path = settings_path();
        let Ok(bytes) = std::fs::read(&path) else {
            return Self::default();
        };
        serde_json::from_slice(&bytes).unwrap_or_else(|err| {
            eprintln!("settings: ignoring {}: {err}", path.display());
            Self::default()
        })
    }

    pub fn save(&self) {
        let path = settings_path();
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match serde_json::to_vec_pretty(self) {
            Ok(bytes) => {
                if let Err(err) = std::fs::write(&path, bytes) {
                    eprintln!("settings: cannot write {}: {err}", path.display());
                }
            }
            Err(err) => eprintln!("settings: cannot serialize: {err}"),
        }
    }

    pub fn threshold(&self, pack_value: f32) -> f32 {
        self.threshold_override.unwrap_or(pack_value)
    }
}

pub fn config_dir() -> Option<PathBuf> {
    if let Ok(base) = std::env::var("XDG_CONFIG_HOME") {
        if !base.is_empty() {
            return Some(PathBuf::from(base).join("anima-runner"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            return Some(PathBuf::from(home).join(".config").join("anima-runner"));
        }
    }
    None
}

fn settings_path() -> PathBuf {
    match config_dir() {
        Some(dir) => dir.join("settings.json"),
        None => PathBuf::from("anima-runner-settings.json"),
    }
}
