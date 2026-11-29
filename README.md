[English](README.md) | [Русский](README.ru.md)

# foxbatR

> Named after the **MiG-25 Foxbat** interceptor — built for raw speed, altitude, and zero bloat.

**foxbatR** (`foxbat`) is a high-performance desktop overlay and mascot engine written in pure Rust for **Wayland / Linux** (with X11 & Windows support) featuring native GPU-accelerated AI background matting.

It runs `.mdaa` animation packs, standalone animated assets, and Steam Workshop items as transparent, always-on-top, click-through desktop overlays while keeping memory and VRAM usage tightly bounded.

---

## Key Features

- **Native Wayland & Multi-Desktop Overlays**
  Built on `winit` / `wgpu` / `egui` with native Wayland `layer-shell` integration (`Overlay` and `Top` layers). Renders smoothly above all windows and across virtual desktops with per-pixel alpha, **click-through** input pass-through, and continuous overlay rendering even when the main control window is minimized.

- **Universal Animation Pipeline & 4–10× Lower RAM**
  Supports **APNG** (with full `DisposeOp` / `BlendOp` frame compositing), **GIF**, **WebP**, **MOF**, **Sprite Sheets**, video assets (`MP4`/`WebM`/`MOV` via `ffmpeg`), and `.mdaa` archives. Frames are stored with **native LZ4 in-memory compression** and a persistent disk cache, reducing RAM consumption by **4–10×** compared to uncompressed RGBA frame buffers.

- **Built-in Steam Workshop Downloader**
  Integrated `steamcmd` client with one-click local installation, **anonymous Workshop downloads**, URL/ID parsing, and automatic spawning of downloaded packs/animations directly onto your desktop scene.

- **Custom AOT CUDA Runner (`birefnet-cuda`) + Universal WGPU Fallback**
  - **`birefnet-cuda` (NVIDIA):** Ahead-of-time compiled graph runner for **BiRefNet-ToonOut** (`1024×1024`, **7,674** graph nodes) using **`sm_75` `half2` SIMT** kernels with zero Tensor Core dependency, a **static VRAM arena** (~1.95 GB), up to **9.78 TFLOP/s** on a GTX 1660 SUPER, lazy loading, and automatic idle VRAM unloading (60s) + manual **Unload VRAM**.
  - **`burn-wgpu` (`ISNet-Anime`):** Universal cross-vendor GPU fallback (Vulkan / WGPU) built directly in Rust, supporting `512×512` and `1024×1024` inference grids and batched video/GIF processing.
  - **Live Edge Post-Processing & GPU Chroma Key:** Real-time threshold, feathering, sub-pixel edge shrink, color decontamination, temporal EMA smoothing, and GPU chroma-key + despill preview without re-running inference.

- **Bilingual UI (EN / RU)**
  Automatic locale detection from `$LANG` on first launch (`ru_*` → Russian, otherwise English) and instant one-click **`🌐 EN / RU`** switching in the top-right header, persisted in `scene_state.json`.

- **Architectural Security**
  - **Zero arbitrary script execution (RCE protection):** Declarative JSON/binary pack parsing only — no embedded Python, Lua, or eval runtimes.
  - **Path traversal & injection protection:** Strict archive path containment (`canonicalize().starts_with(...)`), tar-slip validation, and strict numeric `u64` validation for Steam Workshop item/app IDs.

---

## Building

### Requirements

- **Rust 1.88+**
- Linux desktop libraries for `eframe` / `wgpu` (Wayland/X11) and audio (PipeWire/ALSA):

```sh
# Arch Linux example
sudo pacman -S --needed base-devel libx11 libxcb libxkbcommon wayland alsa-lib pipewire
# Optional: ffmpeg for MP4/WebM/MOV video decoding & WebM VP9 export
sudo pacman -S --needed ffmpeg
```

### Build Commands

Standard release build:

```sh
cargo build --release --bin foxbat
```

With CUDA AOT (`birefnet-cuda`) enabled:

```sh
cargo build --release --bin foxbat --features cuda
```

Without CUDA (universal WGPU-only build):

```sh
cargo build --release --bin foxbat --no-default-features
```

Check and run unit tests across the workspace:

```sh
cargo check --workspace
cargo test --workspace
```

---

## Usage

```sh
# Launch the GUI
./target/release/foxbat

# Launch with a pack and start in overlay mode immediately
./target/release/foxbat --run --start-hidden /path/to/pack.mdaa

# Headless pack inspection & self-match sanity check
./target/release/foxbat --inspect /path/to/pack.mdaa

# Headless trigger state-machine simulation (default 8s)
./target/release/foxbat --simulate /path/to/pack.mdaa 8
```

---

## License

This project is licensed under the **Functional Source License, Version 1.1, ALv2 Future License (`FSL-1.1-ALv2`)** — see [LICENSE](LICENSE) for full terms.

Under `FSL-1.1-ALv2`, you may use, copy, modify, and redistribute the software for any Permitted Purpose (including internal use, non-commercial research, and non-commercial education), excluding Competing Use. On the second anniversary of each version's release, it automatically converts to the **Apache License, Version 2.0**.
