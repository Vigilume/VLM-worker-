"""Domain models shared across layers.

* Pydantic v2 frozen models: the external contracts ``VLMInput`` (Layer 2) and
  ``VLMOutput`` + ``SegmentSummary`` + ``ChunkSummary`` + ``ProcessingMetadata`` (Layer 11).
* Frozen dataclasses: internal DTOs passed between layers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .enums import EventType, MediaKind, OutputStatus, PromptKind, ResponseSignal, ResponseType

VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mkv", ".mov"})
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})


def check_path_syntax(path: str, allowed_exts: frozenset[str], kind: str) -> str:
    """Syntax-only path guard (no disk I/O): non-empty, no '..', allowed extension."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"{kind} path must be a non-empty string")
    if "\x00" in path:
        raise ValueError(f"{kind} path contains a NUL byte")
    normalized = path.strip().replace("\\", "/")
    if ".." in PurePosixPath(normalized).parts:
        raise ValueError(f"{kind} path must not contain '..' traversal: {path!r}")
    ext = PurePosixPath(normalized).suffix.lower()
    if ext not in allowed_exts:
        allowed = ", ".join(sorted(allowed_exts))
        raise ValueError(f"{kind} path has unsupported extension {ext or '(none)'!r}; allowed: {allowed}")
    return path.strip()


# --------------------------------------------------------------------------- Layer 2 contract
class VLMInput(BaseModel):
    """Validated, frozen job description (attribute-only, no behaviour)."""

    model_config = ConfigDict(frozen=True, extra="ignore", str_strip_whitespace=True)

    event_id: str = Field(min_length=1)
    event_type: EventType
    is_fight: bool
    is_fall: bool
    is_abandoned_object: bool
    clip_path: Optional[str] = None
    frame_paths: list[str] = Field(default_factory=list)
    zone_id: Optional[str] = None
    max_frames: Optional[int] = Field(default=None, gt=0)

    @field_validator("frame_paths", mode="before")
    @classmethod
    def _none_frame_paths_to_empty(cls, value: Any) -> Any:
        return [] if value is None else value

    @field_validator("clip_path", "zone_id", mode="before")
    @classmethod
    def _blank_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("clip_path")
    @classmethod
    def _check_clip_path(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return check_path_syntax(value, VIDEO_EXTENSIONS, "clip")

    @field_validator("frame_paths")
    @classmethod
    def _check_frame_paths(cls, value: list[str]) -> list[str]:
        return [check_path_syntax(p, IMAGE_EXTENSIONS, "frame") for p in value]

    @model_validator(mode="after")
    def _check_media_route(self) -> "VLMInput":
        if sum((self.is_fight, self.is_fall, self.is_abandoned_object)) > 1:
            raise ValueError("at most one of is_fight, is_fall, and is_abandoned_object can be true")
        if self.event_type in (EventType.FIGHT, EventType.FALL, EventType.ABANDONED_OBJECT):
            if not self.clip_path:
                raise ValueError(f"event_type '{self.event_type.value}' requires a non-empty clip_path")
        elif not self.clip_path and not self.frame_paths:
            raise ValueError("event_type 'normal_scene' requires a non-empty clip_path or frame_paths")
        return self


# --------------------------------------------------------------------------- Layer 11 contract
class _FrozenOut(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class SegmentSummary(_FrozenOut):
    group_index: int = Field(ge=0)
    event_type: EventType
    start_s: Optional[float] = Field(default=None, ge=0)
    end_s: Optional[float] = Field(default=None, ge=0)
    chunk_count: int = Field(ge=1)
    summary_text: str = Field(min_length=1)
    was_summarized_by_llm: bool


class ChunkSummary(_FrozenOut):
    chunk_index: int = Field(ge=0)
    group_index: int = Field(ge=0)
    event_type: EventType
    start_s: Optional[float] = Field(default=None, ge=0)
    end_s: Optional[float] = Field(default=None, ge=0)
    description: str = Field(min_length=1)


class ProcessingMetadata(_FrozenOut):
    vision_provider: str
    vision_model: str
    summary_provider: str
    summary_model: str
    prompt_version: str
    clip_duration_s: Optional[float] = Field(default=None, ge=0)
    total_chunks: int = Field(ge=0)
    merged_groups: int = Field(ge=0)
    merge_threshold: float = Field(ge=0)
    total_prompt_tokens: int = Field(ge=0)
    total_completion_tokens: int = Field(ge=0)
    total_latency_ms: float = Field(ge=0)
    total_estimated_cost_usd: float = Field(ge=0)
    processed_at_utc: str


class VLMOutput(_FrozenOut):
    event_id: str = Field(min_length=1)
    event_type: EventType
    zone_id: Optional[str] = None
    is_fight: bool
    is_fall: bool
    is_abandoned_object: bool
    status: OutputStatus
    description: Optional[str] = None
    segments: list[SegmentSummary] = Field(default_factory=list)
    chunks: list[ChunkSummary] = Field(default_factory=list)
    model_version: str
    error: Optional[str] = None
    metadata: ProcessingMetadata


# --------------------------------------------------------------------------- internal DTOs
@dataclass(frozen=True)
class RawMessage:
    """Layer 1 -> Engine envelope around the opaque broker body."""

    body: bytes
    delivery_tag: int
    delivery_count: int = 0
    message_id: Optional[str] = None
    correlation_id: Optional[str] = None
    headers: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LoadedVideoClip:
    resolved_path: Path
    duration_s: float
    native_fps: float
    total_frames: int
    width: int
    height: int
    media_kind: MediaKind = MediaKind.VIDEO


@dataclass(frozen=True)
class LoadedImageSet:
    resolved_paths: list[Path]
    count: int
    media_kind: MediaKind = MediaKind.IMAGES


LoadedMedia = Union[LoadedVideoClip, LoadedImageSet]


@dataclass(frozen=True)
class TimeWindow:
    chunk_index: int
    start_s: float
    end_s: float


@dataclass(frozen=True)
class MediaChunk:
    chunk_index: int
    start_s: Optional[float]
    end_s: Optional[float]
    frames_jpeg: list[bytes]

    @property
    def frame_count(self) -> int:
        return len(self.frames_jpeg)


@dataclass(frozen=True)
class PromptSpec:
    prompt_kind: PromptKind
    system_prompt: str
    user_prompt: str
    prompt_version: str


@dataclass(frozen=True)
class InferenceResponse:
    raw_text: str
    thinking_text: Optional[str]
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    finish_reason: str
    model_name: str
    estimated_cost_usd: float


@dataclass(frozen=True)
class ChunkDescription:
    chunk_index: int
    start_s: Optional[float]
    end_s: Optional[float]
    event_type: EventType
    description: str
    thinking_text: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


@dataclass(frozen=True)
class ChunkGroup:
    group_index: int
    event_type: EventType
    start_s: Optional[float]
    end_s: Optional[float]
    chunks: list[ChunkDescription]
    pairwise_f1_scores: list[float] = field(default_factory=list)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)


@dataclass(frozen=True)
class GroupSummary:
    group_index: int
    event_type: EventType
    start_s: Optional[float]
    end_s: Optional[float]
    chunk_count: int
    summary_text: str
    was_summarized_by_llm: bool
    thinking_text: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


@dataclass(frozen=True)
class SendReceipt:
    event_id: str
    response_type: ResponseType
    signal: ResponseSignal
    payload_bytes: int
    destination: str
    error_detail: Optional[str] = None
