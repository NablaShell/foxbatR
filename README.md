# anima-runner

A clean-room Rust runtime and previewer for **AnimaEngine `.mdaa` animation packs**.

It loads the same pack format as the original Python/Qt runtime, reproduces its
trigger and animation semantics, and renders the animations in transparent,
click-through, always-on-top overlays — one per monitor — while the control
window shows live scores, track state and an activity log.

```
┌────────────────────────── control window ──────────────────────────┐
│ Open pack…  Reload   Run/Stop   Test 3s   Overlay  Audio           │
│ ┌ sidebar ─────┐ ┌ Preview │ Pack │ Log │ Settings ─────────────┐  │
│ │ pack summary │ │  monitor outlines, capture regions,           │  │
│ │ regions      │ │  animations and live scores                   │  │
│ │ tracks       │ │                                              │  │
│ └──────────────┘ └──────────────────────────────────────────────┘  │
│ Activity: trigger / release / sound / sequencer events             │
└────────────────────────────────────────────────────────────────────┘
        + transparent overlays per monitor (click-through, on top)
```

## Features

* **Runs existing packs.** No conversion step, no re-recording: open a `.mdaa`,
  a plain `.zip` or an unpacked pack folder.  For packs whose assets went
  missing (typically Windows `C:\...` paths), an extra assets archive or folder
  can be loaded alongside the pack.
* **Reference-compatible scoring.** The default matcher is bit-for-bit
  identical to the original runtime's aHash (see [Compatibility](#compatibility)).
* **Full trigger state machine.** Anchor and sequencer reference modes,
  `start_frames_to_check`, cooldown (from *activate* or *detect*),
  `stop_on_mismatch` + grace, per-region enable toggles and aggregation
  (mean / min / weighted).
* **Animation tracks.** move / show / hide / sound actions, loop timing,
  animation-speed multiplier, sound events with once-per-loop de-duplication.
  Assets can be APNG, GIF, animated/static WebP, PNG/JPEG, MP4/WebM/MOV/… video
  and sprite sheets.
* **Overlay viewports.** One transparent overlay window per monitor, sized to
  the monitor, always on top, mouse click-through (`XShape` input region on
  X11). Opacity and animation scale are adjustable at runtime.
* **In-app preview.** Monitor outlines, capture regions coloured by live score,
  and the animations themselves rendered on a scaled canvas — including when
  the runtime is stopped.
* **Headless tooling.** `--inspect` prints pack details plus a self-match sanity
  check; `--simulate` runs the trigger machine for N seconds with no display.
* **Small, auditable codebase.** Pure Rust, ~5.2k lines, no Python/OpenCV at
  runtime. Video assets optionally use the system `ffmpeg`; everything else is
  self-contained.

## Build

Requirements: Rust **1.88+** and the usual Linux desktop development libraries
for `eframe`/winit (X11 and/or Wayland) plus audio (PipeWire/ALSA). On Arch:

```sh
sudo pacman -S --needed base-devel libx11 libxcb libxkbcommon wayland \
    alsa-lib pipewire
# Optional: video animation assets (MP4/WebM/MOV/…) are decoded via ffmpeg.
sudo pacman -S --needed ffmpeg
```

Then:

```sh
cargo build --release
# binary: target/release/anima-runner
```

Development build and tests:

```sh
cargo build
cargo test          # 24 unit tests: matcher, runtime, NPY decoder, loader
```

## Usage

```text
anima-runner [OPTIONS] [PACK]

PACK can be a .mdaa/.zip archive or an unpacked pack directory.

OPTIONS:
    -h, --help               Show help
    -i, --inspect <PACK>     Print pack contents and a self-match sanity check
    -s, --simulate <PACK> [S]
                             Run the trigger state machine headlessly for S
                             seconds (default 8) and print track state + sounds
    -a, --assets <PATH>      Extra archive/folder with animation assets and
                             sounds, used when the pack cannot find them itself
    -r, --run                Start the runtime automatically after loading
        --start-hidden       Load the pack without showing the control window
                             (the overlay still renders)

ENVIRONMENT:
    RUST_LOG                 Log filter, e.g. `info` (default) or `debug`
```

Typical session:

```sh
# Inspect a pack before running it
anima-runner --inspect ~/Downloads/MyPack.mdaa

# Open the GUI, then press Run
anima-runner ~/Downloads/MyPack.mdaa

# A pack whose assets point at C:\... can borrow them from another archive
anima-runner --inspect ~/Downloads/MyPack.mdaa --assets ~/Downloads/assets.zip
anima-runner ~/Downloads/MyPack.mdaa --assets ~/Downloads/assets/

# A plain ZIP and an unpacked folder are accepted too
anima-runner ~/Downloads/MyPack.zip
anima-runner ~/Downloads/MyPack/

# Straight to overlay mode (control window still available in the taskbar)
anima-runner --run --start-hidden ~/Downloads/MyPack.mdaa
```

The last opened pack is remembered in
`$XDG_CONFIG_HOME/anima-runner/settings.json` (default
`~/.config/anima-runner/settings.json`) and reloaded on the next start.

### GUI

* **Header bar** — `Open pack…` (archive), `Folder…` (unpacked pack), `Assets…`
  (extra assets archive/folder or clear), `Reload`, `Run`/`Stop`, `Test 3s`
  (plays the animation timeline without capture), `Overlay` (show/hide the
  overlay windows), `Audio` (mute/unmute), plus the current best score /
  threshold and a `TRIGGERED` chip.  Dropping files or folders on the window
  also works: anything containing `pack.json` opens as a pack, the rest is
  treated as an assets source.
* **Sidebar** — pack id, matcher mode, fps/track counts, per-region scores and
  enable checkboxes, and per-track state (visible, timeline position, asset,
  frame count).
* **Preview tab** — the whole virtual desktop with monitor outlines, capture
  regions tinted green/amber/red by score, and live animation sprites.
* **Pack tab** — the same summary printed by `--inspect`.
* **Log tab** — trigger/release, sequencer, cooldown and sound events with
  timestamps, newest first.
* **Settings tab** — threshold/speed overrides, matcher choice, capture rate
  (2–60 Hz), overlay opacity/scale, region-box drawing, audio volume and
  device status.

### Overlay windows

Overlays are created as deferred `egui` viewports, one per monitor, in logical
screen coordinates. They are click-through, undecorated, always on top and
excluded from the taskbar. Animations are drawn at their pack coordinates,
scaled by the *animation scale* setting, with the configured opacity.

`Show region boxes` is **off by default**: drawing the capture regions on the
overlay both covers the apps underneath and feeds the region rectangles back
into subsequent captures, which can change scores. Enable it only for testing.

## Compatibility

The runtime is a line-by-line port of `mdaa_runner.MDaaRunner` from the
reference distribution (`AnimaTriggers/_internal/mdaa_runner.py`), with the
matcher reimplemented in Rust.

### Pack format

* `.mdaa` is a ZIP archive: `pack.json`, `meta.json`, `frames/regionN.npz`,
  `assets/...`, sounds, or any of those embedded at the archive root.
* The loader accepts **any ZIP** (the extension only needs to be `.mdaa` or
  `.zip`) and an **unpacked pack directory** with the same layout.
* Archives and folders with a single wrapper directory (`MyPack/pack.json`) work
  transparently: the shallowest `pack.json` is used and everything is resolved
  relative to it.  Multiple `pack.json` files produce a warning.
* Archive entry names are normalised (`\` → `/`) and **absolute paths, drive
  letters and `..` components are ignored** with a warning.  Nothing is ever
  extracted, so this is purely a safety/robustness guard.
* An optional **assets source** (second ZIP, folder, or a single media file)
  supplies assets and sounds the pack cannot resolve.  Lookup order: exact
  path → path suffix → case-insensitive match → file name anywhere in the tree,
  so nested asset folders (`gfx/animations/hero.png`) work regardless of how
  the pack stored the original path.
* NPY/NPZ tensors are parsed directly (`src/npy.rs`), including big/little
  endian, all common dtypes and fortran-order arrays. Expected frame shape is
  `(frames, h, w, 3)` RGB `uint8`; a single `(h, w, 3)` frame is accepted too.
* Missing `meta.json`, unreadable assets or absent reference frames are
  reported as pack warnings instead of aborting the load. `--inspect` and the
  sidebar show them.
* Event clip bounds (`start_index`/`end_index`) are applied to the reference
  frames exactly like the reference runtime.

### Animation assets

Tracks reference an `asset_path` (embedded in the archive, next to the pack, or
an absolute path). The loader picks the decoder by content and extension:

| Kind | Formats | Notes |
|---|---|---|
| Animated raster | APNG (`.apng` or `.png`), GIF, animated WebP | per-frame delays from the container |
| Static raster | PNG, JPEG, WebP | includes non-animated APNG/PNG files |
| Video | MP4, M4V, WebM, MOV, MKV, AVI, OGV, MPG/MPEG | decoded through `ffmpeg`/`ffprobe` into RGBA frames at the video frame rate |
| Sprite sheet | any static image + layout | `sprite` object on the track or a `sprite_config.json` map |
| Audio | WAV, MP3, Ogg Vorbis, FLAC, M4A/AAC/MP4 | `rodio` playback; files embedded or on disk |

A sprite-sheet layout uses the same keys as AnimaEngine's sprite editor and can
be attached directly to a track:

```json
{
  "asset_path": "assets/hero.png",
  "sprite": {
    "frame_width": 64, "frame_height": 64,
    "columns": 8, "rows": 4, "count": 32,
    "frame_time": 100, "start_frame": 1,
    "sheet_padding_left": 0, "sheet_padding_top": 0,
    "sheet_spacing_horizontal": 0, "sheet_spacing_vertical": 0
  }
}
```

`frame_count`, `frame_time`, `sheet_padding_*` and `sheet_spacing_*` are
accepted as aliases; `start_frame` is 1-based and `frame_time` is milliseconds.
Alternatively put an `<asset>.sprite.json` file next to the image, or a
pack-level `sprite_config.json` mapping asset paths (including the editor's
`<path><state>` keys) to the same objects. Cells are played row-major.

Video decoding is capped at 1800 frames and 192 MiB of RGBA data per asset;
longer videos are truncated with a pack warning. A video whose frame is larger
than 4096 px on a side is scaled down before decoding. All decoding happens at
load time, so a pack opens with every frame ready in memory.

### Matching

The reference matcher maps its default mode string (`ORB_HASH`) to the
**aHash-only** branch — it never runs ORB for that mode. `anima-runner`
reproduces that behaviour exactly:

1. convert to gray (`0.299R + 0.587G + 0.114B`, rounded);
2. if the longest side exceeds **360 px**, scale it down with rounded
   dimensions and *area* interpolation;
3. resize the result to **8×8** with exact fractional-area resampling;
4. set a bit for every pixel **strictly greater** than the mean;
5. score = `1 - hamming/64`.

Steps 2–4 were validated bit-for-bit against the Python/OpenCV reference for
all 24 frames of `samples/demo.mdaa` (zero hamming distance), and against
generated packs. That matters because thresholds stored in old packs were tuned
on exactly these hashes.

Optional matchers (Settings → Matcher) trade exact compatibility for
robustness on HUDs and text:

| Setting | Score |
|---|---|
| `Pack default` | whatever the pack asks for, mapped like the reference |
| `aHash` | runtime-compatible, as above |
| `aHash + NCC` | `0.65 · NCC + 0.35 · aHash` |
| `aHash + NCC (SIFT-like)` | `0.85 · NCC + 0.15 · aHash` |

NCC is zero-mean normalized cross-correlation on a 32×32 thumbnail. It behaves
like the reference's ORB/SIFT inlier ratio on same-position screen regions but
needs no OpenCV. Real ORB/SIFT descriptors are intentionally **not**
implemented.

### Runtime semantics

The following behaviours are ported and covered by tests:

* Activation requires `start_frames_to_check` consecutive passing ticks, then
  re-arms after the cooldown (`cooldown_from = activate | detect`).
* In sequencer mode, reference frames are sampled as
  `anchor + k · seq_step` for `k < seq_len`; a step advances only after its own
  consecutive-pass streak, and `loop_delay_ms` delays wrap-around.
* `stop_on_mismatch` with `stop_grace_ms` releases the trigger; release hides
  all tracks and stops audio.
* Track timeline length = `max(t_ms + dur_ms)` over move actions (and `t_ms` for
  other actions). Move positions are **centres**; a move starts at `t_ms` and
  arrives `dur_ms` later, linearly interpolated.
* Tracks with no move actions stay at the reference widget position
  `(200, 200)` (top-left), just like the Qt label created by the original
  runtime.
* Sound actions fire when the playhead crosses them and once per loop; sounds
  may be files next to the pack or embedded in the archive. WAV, MP3, Vorbis,
  FLAC and AAC/MP4 are supported.

## Repository layout

```text
anima-rs/
├── src/
│   ├── npy.rs        NPY/NPZ decoder (dtypes, endianness, fortran order)
│   ├── mdaa.rs       .mdaa archive model + loader (pack/meta/frames/assets)
│   ├── matcher.rs    aHash (reference-exact) + NCC scoring
│   ├── runtime.rs    trigger state machine, sequencer, tracks, sounds
│   ├── capture.rs    xcap capture worker (one in-flight grab, bounded queue)
│   ├── audio.rs      rodio playback for file/embedded sounds
│   ├── settings.rs   JSON settings store
│   ├── app.rs        egui control window + overlay viewports
│   ├── lib.rs        library facade, `inspect`, `simulate`
│   └── main.rs       CLI, root viewport, env_logger
├── examples/
│   └── hashdump.rs   prints per-frame aHash bits (compatibility debugging)
├── samples/
│   ├── demo.mdaa     generated demo pack (GIF + PNG tracks)
│   └── formats.mdaa  APNG / WebP / sprite sheet / MP4 tracks
└── tools/
    ├── make_sample_mdaa.py    regenerates samples/demo.mdaa
    └── make_formats_mdaa.py   regenerates samples/formats.mdaa
```

Regenerate the sample packs (needs Python with `numpy` and `Pillow`; the format
pack also needs `ffmpeg` with libx264):

```sh
python3 tools/make_sample_mdaa.py samples/demo.mdaa
python3 tools/make_formats_mdaa.py samples/formats.mdaa
cargo run -- --inspect samples/demo.mdaa
cargo run -- --inspect samples/formats.mdaa
```

`--inspect` ends with `self-match: OK` when every reference frame matches
itself with score 1.000 — a quick regression check for the decoder/matcher.

## Platform notes

### X11

Works with any window manager. Overlays use a 32-bit ARGB visual and an empty
input shape for click-through; a compositing manager (picom, KWin, Mutter,
XFCE) is required for the transparent pixels to blend with the desktop. Without
one the overlay may appear as an opaque rectangle.

### Wayland

Native Wayland (via winit/egui) is supported, but always-on-top, click-through
and — on some compositors — window positioning are compositor policy. GNOME
does not allow clients to place windows or bypass input; KWin and wlroots-based
compositors generally do. If overlays misbehave, forcing the X11 backend
(`WINIT_UNIX_BACKEND=x11` under XWayland) restores the X11 behaviour.

### Headless / CI

The GUI can be smoke-tested under Xvfb when software GL is available. The GL
context must be created before any GPU driver hangs (some NVIDIA setups wedge
`drm_open` for new processes); the scripts used during development hide the DRM
nodes in a private mount namespace so Mesa falls back to llvmpipe, then run:

```sh
Xvfb :97 -screen 0 1600x1000x24 -ac +extension GLX +render -noreset &
DISPLAY=:97 picom --backend xrender --no-fading-openclose &
DISPLAY=:97 LIBGL_ALWAYS_SOFTWARE=1 anima-runner --run pack.mdaa &
DISPLAY=:97 xwininfo -root -tree      # control window + 1600x1000 overlay, Depth 32
```

`--inspect` and `--simulate` need no display at all and are the recommended CI
checks.

## Security

Packs are treated as untrusted input (for example, Steam Workshop downloads):

* No shell, `cmd`/PowerShell, Python or other script engine is invoked. The
  legacy `.Mintera` and `.mddo` files are parsed by a strict Python-literal
  parser (`src/mintera.rs`); calls, imports, operators and comprehensions are
  rejected, so the old `eval(...)` RCE vectors are inert.
* `.mdaa`/`.zip` entry names are validated with
  `zip::read::ZipFile::enclosed_name()`; absolute paths and `..` escapes are
  ignored. Nothing is ever extracted to disk.
* All on-disk asset lookups (unpacked packs, assets next to an archive, sprite
  sidecars) go through `resolve_safe_asset_path`, which rejects URLs, absolute
  paths, drive letters/UNC paths and `..`, then canonicalizes the result and
  verifies it stays inside the pack root (including through symlinks).
* Resource caps apply to archive members and total unpacked bytes, image
  dimensions/allocations, animation frame counts and bytes, sprite-sheet cells,
  NPY shapes/payloads, and decoded video frames/side lengths.
* `ffmpeg`/`ffprobe` are launched directly with an argument vector (no shell),
  with `-nostdin` and frame/size caps. They are still native media decoders, so
  keep the installed ffmpeg and GPU/media libraries up to date.

## Limitations

* The GUI is a runtime/previewer, not an editor: it cannot record regions or
  author packs. Use the original AnimaEngine editor for that.
* No ORB/SIFT descriptor matching; robustness options are NCC-based (see above).
* Overlay animations are composited by the OS, so their visibility depends on a
  working compositor and on compositor-specific always-on-top rules.
* Video animation assets require `ffmpeg`/`ffprobe` in `PATH`; without them the
  affected tracks are reported as pack warnings and the rest of the pack still
  runs.
* Animated assets are decoded into memory when the pack loads. Very long videos
  are capped (see [Animation assets](#animation-assets)).

## License

MIT.
