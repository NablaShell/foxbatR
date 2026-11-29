#!/usr/bin/env python3
"""Generate a self-contained demo .mdaa pack.

The pack exercises everything the Rust runner implements:

* two capture regions with recorded frame tensors (``frames/regionN.npz``)
* anchor-reference matching + threshold / start_frames / cooldown
* a GIF animation with move / hide / show / sound actions
* a static PNG track
* an embedded WAV sound

Usage::

    python3 tools/make_sample_mdaa.py samples/demo.mdaa

Only ``numpy`` and ``Pillow`` are required (both are used by the original
editor too).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import struct
import sys
import wave
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def make_region_frames(kind: int, count: int, w: int, h: int) -> np.ndarray:
    frames = np.zeros((count, h, w, 3), dtype=np.uint8)
    for t in range(count):
        img = Image.new("RGB", (w, h), (22, 26, 36))
        draw = ImageDraw.Draw(img)
        # Static "UI" skeleton so aHash has real structure to hash.
        draw.rectangle([2, 2, w - 3, h - 3], outline=(70, 80, 100), width=2)
        if kind == 0:
            draw.rectangle([10, 10, 90, 34], fill=(40, 120, 190))
            draw.text((16, 16), "STATUS", fill=(240, 244, 250))
            # A blinking / moving indicator (the "matchable" bit).
            x = 20 + (t * 7) % max(1, w - 60)
            draw.ellipse([x, h - 44, x + 26, h - 18], fill=(120, 230, 150))
            for i, label in enumerate(["alpha", "beta", "gamma"]):
                draw.text((12, 44 + i * 16), label, fill=(170, 178, 192))
        else:
            draw.rectangle([0, 0, w, 26], fill=(55, 48, 85))
            draw.text((8, 6), "INVENTORY", fill=(235, 230, 255))
            for i in range(4):
                draw.rectangle(
                    [8 + i * 34, 36, 8 + i * 34 + 28, 64],
                    fill=(60 + i * 12, 70, 95),
                )
            # moving highlight
            hx = 8 + ((t * 11) % max(1, w - 80))
            draw.rectangle([hx, 32, hx + 30, 68], outline=(255, 205, 90), width=2)
        frames[t] = np.asarray(img, dtype=np.uint8)
    return frames


def make_gif(path_frames: int = 8, size: int = 72) -> bytes:
    imgs = []
    for i in range(path_frames):
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        phase = i / path_frames
        y = int(10 + 12 * math.sin(phase * math.tau))
        d.ellipse([10, y, size - 10, y + size - 20], fill=(120, 210, 255, 230))
        d.ellipse([24, y + 14, 34, y + 24], fill=(20, 30, 45, 255))
        d.ellipse([38, y + 14, 48, y + 24], fill=(20, 30, 45, 255))
        d.arc([24, y + 26, 48, y + 44], 20, 160, fill=(20, 30, 45, 255), width=3)
        imgs.append(img.convert("P", palette=Image.Palette.ADAPTIVE))
    buf = io.BytesIO()
    imgs[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=imgs[1:],
        duration=80,
        loop=0,
        transparency=0,
        disposal=2,
    )
    return buf.getvalue()


def make_png(size: int = 56, color=(255, 160, 90)) -> bytes:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([2, 2, size - 3, size - 3], fill=(*color, 235))
    d.text((size * 0.32, size * 0.3), "A", fill=(30, 24, 18, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_wav(freq: float = 880.0, seconds: float = 0.35, rate: int = 22050) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        count = int(seconds * rate)
        samples = bytearray()
        for i in range(count):
            env = min(1.0, i / 400.0) * min(1.0, (count - i) / 1200.0)
            value = int(18000 * env * math.sin(2 * math.pi * freq * i / rate))
            samples += struct.pack("<h", value)
        w.writeframes(bytes(samples))
    return buf.getvalue()


def npz_bytes(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, frames=array)
    return buf.getvalue()


def build(out: Path) -> None:
    region0 = make_region_frames(0, 12, 240, 120)
    region1 = make_region_frames(1, 12, 180, 90)

    pack = {
        "id": "demo-pack",
        "name": "Anima Demo",
        "created_ts": 1730000000.0,
        "regions": [
            {
                "id": "reg-status",
                "x": 120,
                "y": 140,
                "w": 240,
                "h": 120,
                "kind": "rect",
                "points": None,
                "name": "HUD status",
            },
            {
                "id": "reg-inventory",
                "x": 420,
                "y": 160,
                "w": 180,
                "h": 90,
                "kind": "rect",
                "points": None,
                "name": "Inventory",
            },
        ],
        "event": {
            "id": "evt-1",
            "name": "demo event",
            "fps": 30.0,
            "frame_count": 12,
            "start_index": 0,
            "end_index": 11,
        },
        "match": {
            "mode": "ORB_HASH",
            "threshold": 0.82,
            "agg": "mean",
            "region_weights": {"reg-status": 1.0, "reg-inventory": 0.8},
            "cooldown_ms": 800,
            "start_frames_to_check": 3,
            "stop_on_mismatch": True,
            "stop_grace_ms": 300,
            "cooldown_from": "activate",
            "ref_mode": "anchor",
            "ref_frame_index": 0,
            "seq_len": 8,
            "seq_step": 1,
        },
        "animations": [
            {
                "id": "trk-bouncer",
                "name": "Bouncer",
                "asset_path": "assets/bouncer.gif",
                "start_visible": True,
                "actions": [
                    {"t_ms": 0, "kind": "move", "x": 300, "y": 220, "dur_ms": 0},
                    {
                        "t_ms": 300,
                        "kind": "move",
                        "x": 760,
                        "y": 300,
                        "dur_ms": 1400,
                    },
                    {
                        "t_ms": 1900,
                        "kind": "move",
                        "x": 760,
                        "y": 520,
                        "dur_ms": 900,
                    },
                    {"t_ms": 2900, "kind": "hide"},
                    {"t_ms": 3300, "kind": "show"},
                    {"t_ms": 500, "kind": "sound", "path": "beep.wav", "volume": 0.6},
                ],
            },
            {
                "id": "trk-badge",
                "name": "Badge",
                "asset_path": "assets/badge.png",
                "start_visible": True,
                "actions": [
                    {"t_ms": 0, "kind": "move", "x": 80, "y": 80, "dur_ms": 0},
                ],
            },
        ],
        "action_speed": 1.0,
    }

    meta = {
        "speed_mult": 1.0,
        "anim_speed_mult": 1.0,
        "confirm_cfg": {
            "loop_delay_ms": 250,
            "mode": "ORB_HASH",
            "threshold": 0.82,
            "ref_mode": "anchor",
            "ref_frame_index": 0,
            "seq_len": 8,
            "seq_step": 1,
            "cooldown_from": "activate",
            "cooldown_ms": 800,
            "start_frames_to_check": 3,
            "stop_on_mismatch": True,
            "stop_grace_ms": 300,
        },
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pack.json", json.dumps(pack, indent=2))
        zf.writestr("meta.json", json.dumps(meta, indent=2))
        zf.writestr("frames/region0.npz", npz_bytes(region0))
        zf.writestr("frames/region1.npz", npz_bytes(region1))
        zf.writestr("assets/bouncer.gif", make_gif())
        zf.writestr("assets/badge.png", make_png())
        zf.writestr("beep.wav", make_wav())

    size_kb = out.stat().st_size / 1024
    print(f"wrote {out} ({size_kb:.1f} KiB)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "out",
        nargs="?",
        default="samples/demo.mdaa",
        help="output .mdaa path (default: samples/demo.mdaa)",
    )
    args = parser.parse_args()
    build(Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
