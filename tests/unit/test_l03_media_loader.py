"""Layer 3 - LocalDiskMediaLoader on real files (L3-TC-01 .. L3-TC-07 + edge cases)."""
import os

import pytest

from src.config.worker_config import StorageConfig
from src.domain.enums import EventType, MediaKind
from src.domain.exceptions import MediaDomainError
from src.domain.models import VLMInput
from src.media.loader import LocalDiskMediaLoader
from tests.conftest import write_audio_only, write_image, write_video


def _job(**kw):
    base = dict(event_id="evt-1", event_type=EventType.FIGHT, is_fight=True, is_fall=False,
                is_abandoned_object=False, clip_path="clip.mp4")
    base.update(kw)
    return VLMInput(**base)


def _loader(root, **kw):
    return LocalDiskMediaLoader(StorageConfig(shared_storage_root=root, **kw))


def test_l3_tc01_valid_clip_metadata(storage_root):
    write_video(storage_root / "zone/clip.mp4", seconds=9.0, fps=30, width=320, height=240)
    clip = _loader(storage_root).load(_job(clip_path="zone/clip.mp4"))
    assert clip.media_kind is MediaKind.VIDEO
    assert clip.duration_s == pytest.approx(9.0, abs=0.1)
    assert clip.native_fps == pytest.approx(30.0, abs=0.5)
    assert (clip.width, clip.height) == (320, 240)
    assert clip.total_frames == pytest.approx(270, abs=3)
    assert clip.resolved_path.is_absolute()


def test_absolute_path_inside_root_is_accepted(storage_root):
    path = write_video(storage_root / "abs.mp4", 2.0, 10)
    clip = _loader(storage_root).load(_job(clip_path=str(path)))
    assert clip.resolved_path == path.resolve()


def test_l3_tc02_frame_paths(storage_root):
    for i in range(4):
        write_image(storage_root / f"frames/{i}.jpg")
    media = _loader(storage_root).load(_job(event_type=EventType.NORMAL_SCENE, is_fight=False, clip_path=None,
                                            frame_paths=[f"frames/{i}.jpg" for i in range(4)]))
    assert media.media_kind is MediaKind.IMAGES and media.count == 4
    assert [p.name for p in media.resolved_paths] == ["0.jpg", "1.jpg", "2.jpg", "3.jpg"]


def test_l3_tc03_missing_file(storage_root):
    with pytest.raises(MediaDomainError, match="File not found") as info:
        _loader(storage_root).load(_job(clip_path="nope/missing.mp4"))
    assert info.value.event_id == "evt-1"


def test_l3_tc04_absolute_path_outside_root(storage_root, tmp_path):
    outside = write_video(tmp_path / "outside.mp4", 1.0, 10)
    with pytest.raises(MediaDomainError, match="outside storage root"):
        _loader(storage_root).load(_job(clip_path=str(outside)))


def test_l3_tc04_symlink_escape(storage_root, tmp_path):
    outside = write_video(tmp_path / "secret.mp4", 1.0, 10)
    link = storage_root / "link.mp4"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not permitted on this OS/user")
    with pytest.raises(MediaDomainError, match="outside storage root"):
        _loader(storage_root).load(_job(clip_path="link.mp4"))


def test_l3_tc05_zero_byte_and_corrupt_clip(storage_root):
    (storage_root / "empty.mp4").write_bytes(b"")
    with pytest.raises(MediaDomainError, match="0 bytes"):
        _loader(storage_root).load(_job(clip_path="empty.mp4"))
    (storage_root / "junk.mp4").write_bytes(os.urandom(4096))
    with pytest.raises(MediaDomainError, match="Corrupt video clip"):
        _loader(storage_root).load(_job(clip_path="junk.mp4"))


def test_l3_tc05_truncated_clip(storage_root):
    good = write_video(storage_root / "good.mp4", 3.0, 25)
    data = good.read_bytes()
    (storage_root / "trunc.mp4").write_bytes(data[: len(data) // 3])
    with pytest.raises(MediaDomainError):
        _loader(storage_root).load(_job(clip_path="trunc.mp4"))


def test_l3_tc06_audio_only_clip(storage_root):
    write_audio_only(storage_root / "audio.mp4")
    with pytest.raises(MediaDomainError, match="No video stream"):
        _loader(storage_root).load(_job(clip_path="audio.mp4"))


def test_l3_tc07_one_corrupt_image_named(storage_root):
    for i in range(4):
        write_image(storage_root / f"f/{i}.jpg")
    (storage_root / "f/2.jpg").write_bytes(b"not an image at all")
    with pytest.raises(MediaDomainError, match=r"Corrupt image: .*2\.jpg") as info:
        _loader(storage_root).load(_job(event_type=EventType.NORMAL_SCENE, is_fight=False, clip_path=None,
                                        frame_paths=[f"f/{i}.jpg" for i in range(4)]))
    assert info.value.failed_path.endswith("2.jpg")


def test_file_too_large_and_too_short(storage_root):
    write_video(storage_root / "c.mp4", 1.0, 10)
    with pytest.raises(MediaDomainError, match="too short"):
        _loader(storage_root, min_clip_duration_s=5.0).load(_job(clip_path="c.mp4"))
    big = storage_root / "big.mp4"
    with big.open("wb") as fh:
        fh.truncate(2 * 1024 * 1024)
    with pytest.raises(MediaDomainError, match="too large"):
        _loader(storage_root, max_file_size_mb=1).load(_job(clip_path="big.mp4"))


def test_clip_path_wins_over_frame_paths(storage_root):
    write_video(storage_root / "c.mp4", 2.0, 10)
    media = _loader(storage_root).load(_job(event_type=EventType.NORMAL_SCENE, is_fight=False, clip_path="c.mp4",
                                            frame_paths=["missing.jpg"]))
    assert media.media_kind is MediaKind.VIDEO


def test_directory_instead_of_file(storage_root):
    (storage_root / "dir.mp4").mkdir()
    with pytest.raises(MediaDomainError, match="Not a regular file"):
        _loader(storage_root).load(_job(clip_path="dir.mp4"))
