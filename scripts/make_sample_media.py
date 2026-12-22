"""Create synthetic sample media + a sample jobs file for local runs and smoke tests.

    python scripts/make_sample_media.py [--root samples/evidence] [--jobs samples/sample_jobs.json]

Writes (inside --root):
  zone-lobby-01/evt-demo-fight.mp4      9.0 s, 30 fps, 1280x720  -> 3 chunks
  zone-corridor-02/evt-demo-fall.mp4    7.2 s, 25 fps,  960x540  -> 3 chunks (tail 1.2 s kept)
  zone-parking-03/frame_00..05.jpg      6 still frames 1920x1080 (normal_scene, frame_paths)
and a jobs file with one job of each kind plus one poison message and one contract error.
The clips are moving coloured shapes: good enough to exercise the full pipeline, but a real
VLM will of course describe shapes, not people. Use real CCTV clips for quality checks.
"""
from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import av
from PIL import Image, ImageDraw


def _frame(i: int, total: int, w: int, h: int, palette: tuple) -> Image.Image:
    img = Image.new("RGB", (w, h), palette[0])
    draw = ImageDraw.Draw(img)
    x = int((w - 160) * i / max(total - 1, 1))
    y = int(h * 0.5 + h * 0.25 * ((i // 15) % 2 * 2 - 1) * 0.5)
    draw.rectangle([x, y - 80, x + 160, y + 80], fill=palette[1])
    draw.ellipse([w - x - 140, h // 3, w - x, h // 3 + 140], fill=palette[2])
    draw.text((20, 20), f"frame {i}", fill=(255, 255, 255))
    return img


def make_clip(path: Path, seconds: float, fps: int, w: int, h: int, palette: tuple) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    total = int(round(seconds * fps))
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264" if "libx264" in av.codecs_available else "mpeg4", rate=Fraction(fps))
        cctx = stream.codec_context
        cctx.width, cctx.height, cctx.pix_fmt = w, h, "yuv420p"
        for i in range(total):
            frame = av.VideoFrame.from_image(_frame(i, total, w, h, palette))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="samples/evidence")
    parser.add_argument("--jobs", default="samples/sample_jobs.json")
    args = parser.parse_args()
    root = Path(args.root)

    make_clip(root / "zone-lobby-01/evt-demo-fight.mp4", 9.0, 30, 1280, 720, ((20, 30, 40), (200, 40, 40), (40, 120, 220)))
    make_clip(root / "zone-corridor-02/evt-demo-fall.mp4", 7.2, 25, 960, 540, ((60, 60, 60), (230, 200, 30), (30, 200, 120)))
    frames_dir = root / "zone-parking-03"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for i in range(6):
        _frame(i, 6, 1920, 1080, ((10, 60, 20), (240, 240, 240), (220, 90, 30))).save(frames_dir / f"frame_{i:02d}.jpg", quality=90)

    jobs = [
        {"event_id": "evt-demo-fight-001", "event_type": "fight", "is_fight": True, "is_fall": False,
         "is_abandoned_object": False, "clip_path": "zone-lobby-01/evt-demo-fight.mp4", "frame_paths": [],
         "zone_id": "zone-lobby-01", "max_frames": None},
        {"event_id": "evt-demo-fall-002", "event_type": "fall", "is_fight": False, "is_fall": True,
         "is_abandoned_object": False, "clip_path": "zone-corridor-02/evt-demo-fall.mp4",
         "zone_id": "zone-corridor-02"},
        {"event_id": "evt-demo-scene-003", "event_type": "normal_scene", "is_fight": False, "is_fall": False,
         "is_abandoned_object": False, "clip_path": None,
         "frame_paths": [f"zone-parking-03/frame_{i:02d}.jpg" for i in range(6)],
         "zone_id": "zone-parking-03", "max_frames": 6},
        {"event_id": "evt-demo-missing-004", "event_type": "fall", "is_fight": False, "is_fall": True,
         "is_abandoned_object": False, "clip_path": "zone-corridor-02/does-not-exist.mp4",
         "zone_id": "zone-corridor-02"},
        "{ this is a poison message without event_id",
    ]
    Path(args.jobs).parent.mkdir(parents=True, exist_ok=True)
    Path(args.jobs).write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    print(f"sample media written under {root.resolve()}")
    print(f"sample jobs written to {Path(args.jobs).resolve()} ({len(jobs)} messages)")


if __name__ == "__main__":
    main()
