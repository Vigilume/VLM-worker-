"""Layer 4 - windows, 8 FPS sampling and JPEG encoding on real video (L4-TC-01 .. L4-TC-07)."""
import io

import pytest
from PIL import Image

from src.config.worker_config import PreprocessingConfig, StorageConfig
from src.domain.enums import EventType
from src.domain.exceptions import MediaDomainError
from src.domain.models import LoadedImageSet, VLMInput
from src.media.loader import LocalDiskMediaLoader
from src.preprocessing import FrameEncoder, MediaPreprocessorFactory, build_time_windows, fit_within, uniform_indices
from tests.conftest import write_image, write_video

JOB = VLMInput(event_id="evt-1", event_type=EventType.FIGHT, is_fight=True, is_fall=False,
               is_abandoned_object=False, clip_path="c.mp4")


def _chunks(root, seconds, fps, cfg=None, **job_kw):
    write_video(root / "c.mp4", seconds, fps)
    clip = LocalDiskMediaLoader(StorageConfig(shared_storage_root=root)).load(JOB)
    return MediaPreprocessorFactory(cfg or PreprocessingConfig()).preprocess(clip, JOB)


@pytest.mark.parametrize("duration, expected", [
    (9.0, [(0.0, 3.0), (3.0, 6.0), (6.0, 9.0)]),
    (7.2, [(0.0, 3.0), (3.0, 6.0), (6.0, 7.2)]),
    (6.3, [(0.0, 3.0), (3.0, 6.3)]),
    (6.5, [(0.0, 3.0), (3.0, 6.0), (6.0, 6.5)]),     # tail exactly 0.5 s is kept
    (1.8, [(0.0, 1.8)]),
    (0.3, [(0.0, 0.3)]),
    (108.0, [(i * 3.0, (i + 1) * 3.0) for i in range(36)]),
    (0.0, []),
])
def test_window_planning_and_tail_merge(duration, expected):
    windows = build_time_windows(duration, 3.0, 0.5)
    flat = [v for w in windows for v in (w.start_s, w.end_s)]
    assert flat == pytest.approx([v for pair in expected for v in pair])
    assert [w.chunk_index for w in windows] == list(range(len(expected)))


def test_l4_tc01_nine_seconds_at_30fps(storage_root):
    chunks = _chunks(storage_root, 9.0, 30)
    assert [(c.start_s, c.end_s) for c in chunks] == [(0.0, 3.0), (3.0, 6.0), (6.0, 9.0)]
    assert [c.frame_count for c in chunks] == [24, 24, 24]
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    assert all(f[:2] == b"\xff\xd8" for c in chunks for f in c.frames_jpeg)  # JPEG magic


def test_l4_tc02_tail_kept(storage_root):
    chunks = _chunks(storage_root, 7.2, 25)
    assert [(c.start_s, c.end_s) for c in chunks] == [(0.0, 3.0), (3.0, 6.0), (6.0, 7.2)]
    assert chunks[2].frame_count == pytest.approx(10, abs=1)


def test_l4_tc03_short_tail_merged(storage_root):
    chunks = _chunks(storage_root, 6.3, 30)
    assert [(c.start_s, c.end_s) for c in chunks] == [(0.0, 3.0), (3.0, 6.3)]
    assert 25 <= chunks[1].frame_count <= 28
    assert all(c.frame_count <= 32 for c in chunks)


def test_l4_tc04_short_clip(storage_root):
    chunks = _chunks(storage_root, 2.0, 30)
    assert len(chunks) == 1 and chunks[0].start_s == 0.0 and chunks[0].end_s == pytest.approx(2.0, abs=0.05)
    assert chunks[0].frame_count == 16


def test_l4_tc05_low_fps_no_duplicates(storage_root):
    chunks = _chunks(storage_root, 6.0, 4)
    assert len(chunks) == 2
    assert [c.frame_count for c in chunks] == [12, 12]
    for c in chunks:
        assert len(set(c.frames_jpeg)) == len(c.frames_jpeg)  # every frame is a different native frame


def test_l4_tc06_image_set_single_untimed_chunk(storage_root):
    paths = [write_image(storage_root / f"{i}.jpg", 1920, 1080) for i in range(6)]
    chunks = MediaPreprocessorFactory(PreprocessingConfig()).preprocess(LoadedImageSet(paths, 6), JOB)
    assert len(chunks) == 1
    c = chunks[0]
    assert (c.chunk_index, c.start_s, c.end_s, c.frame_count) == (0, None, None, 6)
    assert all(max(Image.open(io.BytesIO(f)).size) <= 896 for f in c.frames_jpeg)


def test_l4_tc07_aspect_ratio_preserved():
    img = Image.new("RGB", (1920, 1080), (1, 2, 3))
    out = Image.open(io.BytesIO(FrameEncoder(896, 92).resize_and_encode(img)))
    assert out.size == (896, 504) and out.format == "JPEG"
    assert fit_within(1080, 1920, 896) == (504, 896)       # portrait
    assert fit_within(640, 480, 896) == (640, 480)         # never upscale


def test_encoder_converts_rgba_and_grayscale():
    enc = FrameEncoder(128, 80)
    for mode in ("RGBA", "L", "P"):
        out = Image.open(io.BytesIO(enc.resize_and_encode(Image.new(mode, (300, 100)))))
        assert out.mode == "RGB" and out.size == (128, 43)


def test_image_set_respects_max_frames_and_default_cap(storage_root):
    paths = [write_image(storage_root / f"{i}.jpg", 64, 64) for i in range(20)]
    factory = MediaPreprocessorFactory(PreprocessingConfig(default_max_frames=16))
    assert factory.preprocess(LoadedImageSet(paths, 20), JOB)[0].frame_count == 16
    job = VLMInput(event_id="e", event_type=EventType.NORMAL_SCENE, is_fight=False, is_fall=False,
                   is_abandoned_object=False, frame_paths=["a.jpg"], max_frames=5)
    assert factory.preprocess(LoadedImageSet(paths, 20), job)[0].frame_count == 5


def test_uniform_indices_spread_and_keep_ends():
    assert uniform_indices(10, 4) == [0, 3, 6, 9]
    assert uniform_indices(3, 5) == [0, 1, 2]
    assert uniform_indices(7, 1) == [0]


def test_max_frames_per_chunk_safety_cap(storage_root):
    chunks = _chunks(storage_root, 9.0, 30, PreprocessingConfig(max_frames_per_chunk=10))
    assert [c.frame_count for c in chunks] == [10, 10, 10]


def test_custom_chunk_duration_and_fps(storage_root):
    chunks = _chunks(storage_root, 8.0, 30, PreprocessingConfig(chunk_duration_s=4.0, target_fps=2.0))
    assert [(c.start_s, c.end_s, c.frame_count) for c in chunks] == [(0.0, 4.0, 8), (4.0, 8.0, 8)]


def test_corrupt_after_probe_raises_domain_error(storage_root, monkeypatch):
    write_video(storage_root / "c.mp4", 3.0, 10)
    clip = LocalDiskMediaLoader(StorageConfig(shared_storage_root=storage_root)).load(JOB)
    (storage_root / "c.mp4").write_bytes(b"garbage" * 100)  # file replaced between Layer 3 and Layer 4
    with pytest.raises(MediaDomainError):
        MediaPreprocessorFactory(PreprocessingConfig()).preprocess(clip, JOB)
