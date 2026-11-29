#!/usr/bin/env python3
"""Generate a pack that exercises every animation asset kind the runner accepts.

Tracks:
  * APNG          (animated PNG)
  * animated WEBP
  * sprite sheet  (PNG + inline `sprite` layout)
  * MP4 video     (decoded through ffmpeg, stored inside the archive)

Requires Pillow, numpy and ffmpeg (with libx264).
"""
import io
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def frames_rgba(n, size, draw_fn):
    out = []
    for i in range(n):
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw_fn(ImageDraw.Draw(img), i, n, size)
        out.append(img)
    return out


def pulse(d, i, n, size):
    c = size // 2
    r = 8 + int(10 * (0.5 + 0.5 * math.sin(i / n * math.tau)))
    d.ellipse([c - r, c - r, c + r, c + r], fill=(80, 200, 255, 230))


def square(d, i, n, size):
    m = 6
    off = int((size - 2 * m - 20) * (i / max(1, n - 1)))
    d.rectangle([m + off, m, m + off + 20, m + 20], fill=(255, 180, 40, 230))


def apng_bytes():
    imgs = frames_rgba(8, 72, pulse)
    buf = io.BytesIO()
    imgs[0].save(
        buf,
        format="PNG",
        save_all=True,
        append_images=imgs[1:],
        duration=90,
        loop=0,
        disposal=1,
    )
    return buf.getvalue()


def webp_bytes():
    imgs = frames_rgba(8, 72, square)
    buf = io.BytesIO()
    imgs[0].save(
        buf,
        format="WEBP",
        save_all=True,
        append_images=imgs[1:],
        duration=90,
        loop=0,
    )
    return buf.getvalue()


def sprite_sheet_bytes():
    cell = 32
    cols, rows = 4, 2
    img = Image.new("RGBA", (cell * cols, cell * rows), (0, 0, 0, 0))
    for i in range(cols * rows):
        cx = (i % cols) * cell
        cy = (i // cols) * cell
        d = ImageDraw.Draw(img)
        d.rectangle([cx + 2, cy + 2, cx + cell - 3, cy + cell - 3], fill=(40, 220, 120, 230))
        d.text((cx + 10, cy + 10), str(i + 1), fill=(0, 0, 0, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), cols, rows


def video_bytes(tmp: Path):
    src = tmp / "src"
    src.mkdir()
    for i in range(16):
        img = Image.new("RGB", (96, 96), (18, 22, 30))
        d = ImageDraw.Draw(img)
        x = int((96 - 32) * (i / 15))
        d.rectangle([x, 32, x + 32, 64], fill=(255, 90, 200))
        img.save(src / f"f{i:03d}.png")
    out = tmp / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-framerate", "16", "-i", str(src / "f%03d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            str(out),
        ],
        check=True,
    )
    return out.read_bytes()


def beep():
    buf = io.BytesIO()
    rate = 22050
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        n = int(0.2 * rate)
        for i in range(n):
            env = min(1.0, i / 300.0) * min(1.0, (n - i) / 900.0)
            w.writeframes(struct.pack("<h", int(12000 * env * math.sin(2 * math.pi * 900 * i / rate))))
    return buf.getvalue()


def main(out_path):
    sheet, cols, rows = sprite_sheet_bytes()
    with tempfile.TemporaryDirectory() as td:
        video = video_bytes(Path(td))

    pack = {
        "id": "formats-demo",
        "name": "Format Demo",
        "created_ts": 1730000000.0,
        "regions": [{
            "id": "reg", "x": 1300, "y": 850, "w": 120, "h": 90,
            "kind": "rect", "points": None, "name": "Solid corner",
        }],
        "event": {"id": "evt", "name": "trigger", "fps": 30.0,
                  "frame_count": 12, "start_index": 0, "end_index": 11},
        "match": {
            "mode": "ORB_HASH", "threshold": 0.9, "agg": "mean",
            "region_weights": {"reg": 1.0},
            "cooldown_ms": 500, "start_frames_to_check": 2,
            "stop_on_mismatch": True, "stop_grace_ms": 300,
            "cooldown_from": "activate", "ref_mode": "anchor",
            "ref_frame_index": 0, "seq_len": 8, "seq_step": 1,
        },
        "animations": [
            {
                "id": "apng", "name": "APNG", "asset_path": "assets/pulse.png",
                "start_visible": True,
                "actions": [
                    {"t_ms": 0, "kind": "move", "x": 300, "y": 250, "dur_ms": 0},
                    {"t_ms": 0, "kind": "sound", "path": "beep.wav", "volume": 0.4},
                ],
            },
            {
                "id": "webp", "name": "WEBP", "asset_path": "assets/square.webp",
                "start_visible": True,
                "actions": [
                    {"t_ms": 0, "kind": "move", "x": 520, "y": 250, "dur_ms": 0},
                ],
            },
            {
                "id": "sheet", "name": "Sprite sheet", "asset_path": "assets/sheet.png",
                "start_visible": True,
                "sprite": {
                    "frame_width": 32, "frame_height": 32,
                    "columns": cols, "rows": rows,
                    "count": cols * rows, "frame_time": 90, "start_frame": 1,
                },
                "actions": [
                    {"t_ms": 0, "kind": "move", "x": 740, "y": 250, "dur_ms": 0},
                ],
            },
            {
                "id": "mp4", "name": "MP4", "asset_path": "assets/clip.mp4",
                "start_visible": True,
                "actions": [
                    {"t_ms": 0, "kind": "move", "x": 960, "y": 250, "dur_ms": 0},
                ],
            },
        ],
        "action_speed": 1.0,
    }
    meta = {"speed_mult": 1.0, "anim_speed_mult": 1.0,
            "confirm_cfg": {"loop_delay_ms": 0, "mode": "ORB_HASH",
                            "threshold": 0.9, "ref_mode": "anchor",
                            "ref_frame_index": 0, "seq_len": 8, "seq_step": 1,
                            "cooldown_from": "activate", "cooldown_ms": 500,
                            "start_frames_to_check": 2, "stop_on_mismatch": True,
                            "stop_grace_ms": 300}}

    frames = np.full((12, 90, 120, 3), 128, dtype=np.uint8)
    buf = io.BytesIO()
    np.savez_compressed(buf, frames=frames)

    out = Path(out_path)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("pack.json", json.dumps(pack, indent=2))
        z.writestr("meta.json", json.dumps(meta, indent=2))
        z.writestr("frames/region0.npz", buf.getvalue())
        z.writestr("assets/pulse.png", apng_bytes())
        z.writestr("assets/square.webp", webp_bytes())
        z.writestr("assets/sheet.png", sheet)
        z.writestr("assets/clip.mp4", video)
        z.writestr("beep.wav", beep())
    print("wrote", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "samples/formats.mdaa")
