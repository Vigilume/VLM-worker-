"""Layer 4 - Preprocessing & Clip Routing (3s chunking -> 8 FPS -> 896px JPEG bytes)."""
from __future__ import annotations

import abc
import logging
import math

from ..config.worker_config import PreprocessingConfig
from ..domain.enums import MediaKind
from ..domain.exceptions import MediaDomainError
from ..domain.models import LoadedImageSet, LoadedMedia, LoadedVideoClip, MediaChunk, TimeWindow, VLMInput
from .frame_encoder import FrameEncoder

log = logging.getLogger(__name__)
_EPS = 1e-6


def build_time_windows(duration_s: float, chunk_duration_s: float = 3.0, min_tail_chunk_s: float = 0.5) -> list[TimeWindow]:
    """Plan fixed windows: ``[0-3], [3-6], ...``; a tail shorter than ``min_tail`` merges into the previous window."""
    if duration_s <= 0:
        return []
    full = int(math.floor(duration_s / chunk_duration_s + _EPS))
    if full == 0:
        return [TimeWindow(0, 0.0, round(duration_s, 3))]
    windows = [TimeWindow(i, round(i * chunk_duration_s, 3), round((i + 1) * chunk_duration_s, 3)) for i in range(full)]
    remainder = duration_s - full * chunk_duration_s
    if remainder >= min_tail_chunk_s - _EPS and remainder > _EPS:
        windows.append(TimeWindow(full, windows[-1].end_s, round(duration_s, 3)))
    elif remainder > _EPS:
        last = windows[-1]
        windows[-1] = TimeWindow(last.chunk_index, last.start_s, round(duration_s, 3))
    return windows


def uniform_indices(count: int, limit: int) -> list[int]:
    """Pick ``limit`` evenly spread indices out of ``count`` (always keeps first and last)."""
    if count <= limit:
        return list(range(count))
    if limit == 1:
        return [0]
    return sorted({round(i * (count - 1) / (limit - 1)) for i in range(limit)})


class MediaPreprocessor(abc.ABC):
    @abc.abstractmethod
    def preprocess(self, media: LoadedMedia, job: VLMInput) -> list[MediaChunk]:
        """Return the uniform list of chunks for Layer 8."""


class VideoChunkPreprocessor(MediaPreprocessor):
    def __init__(self, config: PreprocessingConfig, frame_encoder: FrameEncoder) -> None:
        self.config = config
        self.frame_encoder = frame_encoder

    def build_time_windows(self, duration_s: float) -> list[TimeWindow]:
        return build_time_windows(duration_s, self.config.chunk_duration_s, self.config.min_tail_chunk_s)

    def _plan_targets(self, windows: list[TimeWindow]) -> list[tuple[int, float]]:
        step = 1.0 / self.config.target_fps
        targets: list[tuple[int, float]] = []
        for pos, window in enumerate(windows):
            k = 0
            while True:
                t = window.start_s + k * step
                if t >= window.end_s - _EPS:
                    break
                targets.append((pos, t))
                k += 1
        return targets

    def preprocess(self, media: LoadedVideoClip, job: VLMInput) -> list[MediaChunk]:
        import av

        windows = self.build_time_windows(media.duration_s)
        targets = self._plan_targets(windows)
        frames_per_window: list[list[bytes]] = [[] for _ in windows]
        tolerance = 0.5 / media.native_fps if media.native_fps > 0 else 0.0
        try:
            container = av.open(str(media.resolved_path))
        except Exception as exc:
            raise MediaDomainError(job.event_id, f"Corrupt video clip: {media.resolved_path} ({exc})",
                                   str(media.resolved_path)) from exc
        try:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            ti = 0
            first_time = None
            for index, frame in enumerate(container.decode(stream)):
                if ti >= len(targets):
                    break
                t = frame.time
                if t is None:
                    t = index / media.native_fps if media.native_fps > 0 else float(index)
                if first_time is None:
                    first_time = t
                rel = t - first_time
                chosen_window = None
                # One decoded frame may satisfy several targets on low-FPS sources: take it once (no duplicates).
                while ti < len(targets) and rel + tolerance >= targets[ti][1]:
                    chosen_window = targets[ti][0]
                    ti += 1
                if chosen_window is not None:
                    frames_per_window[chosen_window].append(self.frame_encoder.resize_and_encode(frame.to_image()))
        except MediaDomainError:
            raise
        except Exception as exc:
            raise MediaDomainError(job.event_id, f"Video decode error: {media.resolved_path} ({exc})",
                                   str(media.resolved_path)) from exc
        finally:
            container.close()

        chunks: list[MediaChunk] = []
        for window, frames in zip(windows, frames_per_window):
            if not frames:
                log.warning("window produced no frames; skipped",
                            extra={"event_id": job.event_id, "start_s": window.start_s, "end_s": window.end_s})
                continue
            if len(frames) > self.config.max_frames_per_chunk:
                frames = [frames[i] for i in uniform_indices(len(frames), self.config.max_frames_per_chunk)]
            chunks.append(MediaChunk(len(chunks), window.start_s, window.end_s, frames))
        if not chunks:
            raise MediaDomainError(job.event_id, f"No decodable frames in clip: {media.resolved_path}",
                                   str(media.resolved_path))
        log.info("video chunked", extra={"event_id": job.event_id, "chunks": len(chunks),
                                         "frames": [c.frame_count for c in chunks]})
        return chunks


class ImageSetPreprocessor(MediaPreprocessor):
    def __init__(self, config: PreprocessingConfig, frame_encoder: FrameEncoder) -> None:
        self.config = config
        self.frame_encoder = frame_encoder

    @staticmethod
    def uniform_cap(paths: list, limit: int) -> list:
        return [paths[i] for i in uniform_indices(len(paths), limit)]

    def preprocess(self, media: LoadedImageSet, job: VLMInput) -> list[MediaChunk]:
        from PIL import Image

        limit = min(job.max_frames or self.config.default_max_frames, self.config.max_frames_per_chunk)
        frames: list[bytes] = []
        for path in self.uniform_cap(list(media.resolved_paths), limit):
            try:
                with Image.open(path) as img:
                    img.load()
                    frames.append(self.frame_encoder.resize_and_encode(img))
            except Exception as exc:
                raise MediaDomainError(job.event_id, f"Image decode error: {path} ({exc})", str(path)) from exc
        if not frames:
            raise MediaDomainError(job.event_id, "No decodable frames in frame_paths")
        return [MediaChunk(0, None, None, frames)]


class MediaPreprocessorFactory:
    """Routes a LoadedMedia descriptor to the matching strategy."""

    def __init__(self, config: PreprocessingConfig) -> None:
        self.config = config
        encoder = FrameEncoder(config.max_image_side, config.jpeg_quality)
        self._video = VideoChunkPreprocessor(config, encoder)
        self._images = ImageSetPreprocessor(config, encoder)

    def get_preprocessor(self, media: LoadedMedia) -> MediaPreprocessor:
        if media.media_kind is MediaKind.VIDEO:
            return self._video
        if media.media_kind is MediaKind.IMAGES:
            return self._images
        raise ValueError(f"Unsupported media kind: {media.media_kind}")

    def preprocess(self, media: LoadedMedia, job: VLMInput) -> list[MediaChunk]:
        return self.get_preprocessor(media).preprocess(media, job)
