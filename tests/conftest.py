"""Shared fixtures: real media builders (PyAV / Pillow), config + job factories, mock-wired engine."""
from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Optional

import pytest

from src.config.worker_config import (
    InferenceConfig,
    MergingConfig,
    PreprocessingConfig,
    QueueConfig,
    SenderConfig,
    StorageConfig,
    SummarizationConfig,
    WorkerConfig,
)
from src.domain.enums import QueueMode, SenderMode
from src.engine.worker_engine import VLMWorkerEngine
from tests.mocks import MockInferenceClient, MockResultSender, MockSimilarityScorer


# --------------------------------------------------------------------------- media builders
def write_video(path: Path, seconds: float, fps: int, width: int = 320, height: int = 240) -> Path:
    import av
    from PIL import Image, ImageDraw

    path.parent.mkdir(parents=True, exist_ok=True)
    total = int(round(seconds * fps))
    codec = "libx264" if "libx264" in av.codecs_available else "mpeg4"
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream(codec, rate=Fraction(fps))
        cctx = stream.codec_context
        cctx.width, cctx.height, cctx.pix_fmt = width, height, "yuv420p"
        for i in range(total):
            img = Image.new("RGB", (width, height), (20, 20, 20))
            draw = ImageDraw.Draw(img)
            x = int((width - 40) * i / max(total - 1, 1))
            draw.rectangle([x, height // 3, x + 40, height // 3 + 40], fill=(220, 40, 40))
            for packet in stream.encode(av.VideoFrame.from_image(img)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def write_audio_only(path: Path, seconds: float = 1.0) -> Path:
    import av
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    rate = 16000
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("aac", rate=rate)
        samples = (np.sin(np.linspace(0, 440 * 2 * np.pi * seconds, int(rate * seconds))) * 0.2).astype("float32")
        frame_size = 1024
        for start in range(0, len(samples) - frame_size, frame_size):
            frame = av.AudioFrame.from_ndarray(samples[start:start + frame_size].reshape(1, -1), format="fltp", layout="mono")
            frame.sample_rate = rate
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def write_image(path: Path, width: int = 640, height: int = 360, fmt: str = "JPEG") -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), (90, 120, 30)).save(path, format=fmt)
    return path


@pytest.fixture
def storage_root(tmp_path: Path) -> Path:
    root = tmp_path / "evidence"
    root.mkdir()
    return root


# --------------------------------------------------------------------------- config / job factories
def make_config(storage_root: Optional[Path] = None, tmp_path: Optional[Path] = None, **sections: Any) -> WorkerConfig:
    """WorkerConfig with test-friendly defaults; ``sections`` override fields per sub-config,
    e.g. ``make_config(root, merging={"max_chunks_per_group": 2})``."""
    base = WorkerConfig(
        queue=QueueConfig(queue_mode=QueueMode.LOCAL_JSON, health_poll_interval_s=0.01,
                          local_jobs_file=(tmp_path / "jobs.json") if tmp_path else None,
                          local_dlq_file=(tmp_path / "dlq.jsonl") if tmp_path else None),
        storage=StorageConfig(shared_storage_root=storage_root or Path(".")),
        preprocessing=PreprocessingConfig(),
        vision_inference=InferenceConfig(model_name="Qwen/Qwen3-VL-8B-Instruct", enable_thinking=False),
        summary_inference=InferenceConfig(model_name="Qwen/Qwen3-VL-8B-Instruct", enable_thinking=False),
        merging=MergingConfig(),
        summarization=SummarizationConfig(),
        sender=SenderConfig(sender_mode=SenderMode.LOCAL_FILE,
                            local_output_dir=(tmp_path / "results") if tmp_path else Path("./outputs/results")),
    )
    updates = {}
    for name, fields in sections.items():
        updates[name] = replace(getattr(base, name), **fields) if isinstance(fields, dict) else fields
    return replace(base, **updates)


def job_dict(**overrides: Any) -> dict[str, Any]:
    job = {"event_id": "evt-1", "event_type": "fight", "is_fight": True, "is_fall": False,
           "is_abandoned_object": False, "clip_path": "clip.mp4", "frame_paths": [],
           "zone_id": "zone-lobby-01", "max_frames": None}
    job.update(overrides)
    return job


def job_bytes(**overrides: Any) -> bytes:
    return json.dumps(job_dict(**overrides)).encode("utf-8")


def build_engine(config: WorkerConfig, *, vision: Optional[MockInferenceClient] = None,
                 summary: Optional[MockInferenceClient] = None, scorer: Optional[MockSimilarityScorer] = None,
                 sender: Optional[MockResultSender] = None) -> VLMWorkerEngine:
    vision = vision or MockInferenceClient(config.vision_inference)
    summary = summary or vision
    return VLMWorkerEngine.from_config(
        config, scorer=scorer or MockSimilarityScorer(), vision_client=vision, summary_client=summary,
        result_sender=sender or MockResultSender(),
    )
