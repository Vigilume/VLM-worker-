"""Layer 3 - Clip & Media Loader.

Resolves media paths under ``SHARED_STORAGE_ROOT``, blocks root escapes (including
symlinks), verifies existence / size / readability and probes metadata with PyAV
without decoding the whole clip. Any problem -> ``MediaDomainError`` (permanent).
"""
from __future__ import annotations

import abc
import logging
import math
from fractions import Fraction
from pathlib import Path

from ..config.worker_config import StorageConfig
from ..domain.exceptions import MediaDomainError
from ..domain.models import LoadedImageSet, LoadedMedia, LoadedVideoClip, VLMInput

log = logging.getLogger(__name__)


class MediaLoader(abc.ABC):
    """Swappable storage backend (local disk today; S3 / HTTP later)."""

    @abc.abstractmethod
    def load(self, job: VLMInput) -> LoadedMedia:
        """Return a lightweight descriptor of the job's media."""


class LocalDiskMediaLoader(MediaLoader):
    def __init__(self, config: StorageConfig) -> None:
        self.config = config
        self.root = Path(config.shared_storage_root).expanduser().resolve()

    # ------------------------------------------------------------------ public
    def load(self, job: VLMInput) -> LoadedMedia:
        if job.clip_path:  # clip_path wins over frame_paths (normal_scene route precedence)
            path = self._resolve_safe_path(job.clip_path, job.event_id)
            self._verify_file_readable(path, job.event_id)
            return self._probe_video_pyav(path, job.event_id)
        paths = []
        for raw in job.frame_paths:
            path = self._resolve_safe_path(raw, job.event_id)
            self._verify_file_readable(path, job.event_id)
            paths.append(path)
        return self._verify_images(paths, job.event_id)

    # ------------------------------------------------------------------ helpers
    def _resolve_safe_path(self, raw_path: str, event_id: str) -> Path:
        candidate = Path(raw_path.replace("\\", "/")).expanduser()
        if not candidate.is_absolute():
            candidate = self.root / candidate
        try:
            resolved = candidate.resolve(strict=False)  # follows symlinks -> catches symlink escapes
        except (OSError, RuntimeError) as exc:
            raise MediaDomainError(event_id, f"Cannot resolve path: {raw_path} ({exc})", raw_path) from exc
        if resolved != self.root and self.root not in resolved.parents:
            raise MediaDomainError(event_id, f"Path outside storage root: {raw_path}", raw_path)
        return resolved

    def _verify_file_readable(self, path: Path, event_id: str) -> None:
        if not path.exists():
            raise MediaDomainError(event_id, f"File not found: {path}", str(path))
        if not path.is_file():
            raise MediaDomainError(event_id, f"Not a regular file: {path}", str(path))
        size = path.stat().st_size
        if size == 0:
            raise MediaDomainError(event_id, f"Empty file (0 bytes): {path}", str(path))
        max_bytes = self.config.max_file_size_mb * 1024 * 1024
        if size > max_bytes:
            raise MediaDomainError(
                event_id, f"File too large ({size / 1048576:.1f} MB > {self.config.max_file_size_mb} MB): {path}",
                str(path))
        try:
            with path.open("rb") as handle:
                handle.read(1)
        except OSError as exc:
            raise MediaDomainError(event_id, f"File not readable: {path} ({exc})", str(path)) from exc

    def _probe_video_pyav(self, path: Path, event_id: str) -> LoadedVideoClip:
        import av  # local import keeps module importable for pure unit tests

        try:
            container = av.open(str(path))
        except Exception as exc:  # av.error.FFmpegError and friends
            raise MediaDomainError(event_id, f"Corrupt video clip: {path} ({exc})", str(path)) from exc
        try:
            if not container.streams.video:
                raise MediaDomainError(event_id, f"No video stream found: {path}", str(path))
            stream = container.streams.video[0]
            fps = _first_positive(stream.average_rate, stream.guessed_rate, stream.base_rate)
            duration = _stream_duration(container, stream)
            if duration is None or duration <= 0:
                duration = _duration_from_packets(container, stream)
            width = int(stream.codec_context.width or 0)
            height = int(stream.codec_context.height or 0)
            stream_frames = int(stream.frames or 0)
        except MediaDomainError:
            raise
        except Exception as exc:
            raise MediaDomainError(event_id, f"Corrupt video clip: {path} ({exc})", str(path)) from exc
        finally:
            container.close()

        if duration is None or duration <= 0 or width <= 0 or height <= 0:
            raise MediaDomainError(event_id, f"Corrupt video clip (no decodable duration/size): {path}", str(path))
        if duration < self.config.min_clip_duration_s:
            raise MediaDomainError(
                event_id, f"Clip too short ({duration:.2f}s < {self.config.min_clip_duration_s}s): {path}", str(path))
        native_fps = float(fps) if fps else 0.0
        frames = stream_frames or (int(round(duration * native_fps)) if native_fps else 0)
        clip = LoadedVideoClip(
            resolved_path=path, duration_s=round(float(duration), 3), native_fps=round(native_fps, 3),
            total_frames=frames, width=width, height=height,
        )
        log.info("video probed", extra={"event_id": event_id, "path": str(path), "duration_s": clip.duration_s,
                                        "native_fps": clip.native_fps, "size": f"{width}x{height}"})
        return clip

    @staticmethod
    def _verify_images(paths: list[Path], event_id: str) -> LoadedImageSet:
        from PIL import Image, UnidentifiedImageError

        if not paths:
            raise MediaDomainError(event_id, "No frame_paths to load")
        for path in paths:
            try:
                with Image.open(path) as img:
                    img.verify()
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
                raise MediaDomainError(event_id, f"Corrupt image: {path} ({exc})", str(path)) from exc
        return LoadedImageSet(resolved_paths=list(paths), count=len(paths))


# --------------------------------------------------------------------------- PyAV helpers
def _first_positive(*rates):
    for rate in rates:
        try:
            if rate is not None and float(rate) > 0:
                return float(rate)
        except (TypeError, ValueError, ZeroDivisionError):
            continue
    return None


def _stream_duration(container, stream) -> float | None:
    if stream.duration and stream.time_base:
        value = float(stream.duration * Fraction(stream.time_base))
        if value > 0 and math.isfinite(value):
            return value
    if container.duration:
        value = container.duration / 1_000_000  # AV_TIME_BASE microseconds
        if value > 0 and math.isfinite(value):
            return value
    return None


def _duration_from_packets(container, stream) -> float | None:
    """Fallback for containers without duration metadata: demux (not decode) the stream."""
    last_end = None
    first = None
    for packet in container.demux(stream):
        if packet.pts is None or packet.time_base is None:
            continue
        start = float(packet.pts * packet.time_base)
        end = start + float((packet.duration or 0) * packet.time_base)
        first = start if first is None else min(first, start)
        last_end = end if last_end is None else max(last_end, end)
    if last_end is None:
        return None
    return last_end - (first or 0.0)
