"""Smoke-test the vLLM (or Gemini) endpoint configured in .env, using the worker's own adapter.

    python scripts/check_vllm.py [--env-file .env] [--image path.jpg] [--frames 24]

Checks /health, then sends one Pass 1 vision request (N copies of a test frame, like a real
3 s chunk) and one Pass 2 text request, and prints latency, tokens and the model's answers.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw  # noqa: E402

from src.config.worker_config import WorkerConfig  # noqa: E402
from src.domain.enums import EventType  # noqa: E402
from src.domain.models import ChunkDescription, ChunkGroup, VLMInput  # noqa: E402
from src.inference.factory import InferenceClientFactory  # noqa: E402
from src.preprocessing.frame_encoder import FrameEncoder  # noqa: E402
from src.prompts.builders import PromptFactory  # noqa: E402


def test_frame(path: str | None) -> Image.Image:
    if path:
        return Image.open(path)
    img = Image.new("RGB", (1280, 720), (30, 30, 40))
    d = ImageDraw.Draw(img)
    d.rectangle([300, 250, 500, 650], fill=(200, 50, 50))
    d.rectangle([700, 250, 900, 650], fill=(50, 90, 200))
    return img


async def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--env-file", default=".env")
    p.add_argument("--image", default=None)
    p.add_argument("--frames", type=int, default=24)
    args = p.parse_args()
    cfg = WorkerConfig.from_env(args.env_file)
    vision, summary = InferenceClientFactory.create_pair(cfg.vision_inference, cfg.summary_inference)
    try:
        print(f"vision : {cfg.vision_inference.provider_type.value} {cfg.vision_inference.model_name} @ {cfg.vision_inference.vllm_base_url}")
        healthy = await vision.health_check()
        print(f"health : {'OK' if healthy else 'NOT READY'}")
        if not healthy:
            return 1
        enc = FrameEncoder(cfg.preprocessing.max_image_side, cfg.preprocessing.jpeg_quality)
        jpeg = enc.resize_and_encode(test_frame(args.image))
        job = VLMInput(event_id="smoke", event_type=EventType.FIGHT, is_fight=True, is_fall=False,
                       is_abandoned_object=False, clip_path="smoke.mp4", zone_id="zone-smoke")
        factory = PromptFactory()
        resp = await vision.generate_vision([jpeg] * args.frames, factory.get_chunk_builder(job.event_type).build(job))
        print(f"\nPass 1 ({args.frames} frames): {resp.latency_ms:.0f} ms, prompt={resp.prompt_tokens} "
              f"completion={resp.completion_tokens} finish={resp.finish_reason}")
        print("answer :", resp.raw_text)
        if resp.thinking_text:
            print("thinking:", resp.thinking_text[:300], "...")
        group = ChunkGroup(0, EventType.FIGHT, 0.0, 6.0, [
            ChunkDescription(0, 0.0, 3.0, EventType.FIGHT, "Two people argue near the doors."),
            ChunkDescription(1, 3.0, 6.0, EventType.FIGHT, "One person shoves the other."),
        ])
        resp2 = await summary.generate_text(factory.get_summary_builder().build(group, job.zone_id))
        print(f"\nPass 2 (text): {resp2.latency_ms:.0f} ms, prompt={resp2.prompt_tokens} completion={resp2.completion_tokens}")
        print("answer :", resp2.raw_text)
        return 0
    finally:
        await vision.close()
        if summary is not vision:
            await summary.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
