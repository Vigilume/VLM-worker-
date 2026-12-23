"""Layer 11 - OutputAssembler: builds status="ok" / status="error" VLMOutput models."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from ..domain.enums import EventType, OutputStatus
from ..domain.models import (
    ChunkGroup,
    ChunkSummary,
    GroupSummary,
    ProcessingMetadata,
    SegmentSummary,
    VLMInput,
    VLMOutput,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def short_model_name(model: str) -> str:
    return (model or "unknown").rstrip("/").split("/")[-1].lower()


def build_model_version(vision_model: str, summary_model: str, prompt_version: str) -> str:
    vision, summary = short_model_name(vision_model), short_model_name(summary_model)
    models = vision if vision == summary else f"{vision}+{summary}"
    return f"{models}:{prompt_version}"


class OutputAssembler:
    def __init__(self, model_version: str) -> None:
        self.model_version = model_version

    def build_success(
        self,
        job: VLMInput,
        groups: list[ChunkGroup],
        summaries: list[GroupSummary],
        meta: ProcessingMetadata,
    ) -> VLMOutput:
        segments = [
            SegmentSummary(
                group_index=s.group_index, event_type=s.event_type, start_s=s.start_s, end_s=s.end_s,
                chunk_count=s.chunk_count, summary_text=s.summary_text, was_summarized_by_llm=s.was_summarized_by_llm,
            )
            for s in sorted(summaries, key=lambda x: x.group_index)
        ]
        chunk_rows = []
        for group in groups:
            for chunk in group.chunks:
                chunk_rows.append(ChunkSummary(
                    chunk_index=chunk.chunk_index, group_index=group.group_index, event_type=chunk.event_type,
                    start_s=chunk.start_s, end_s=chunk.end_s, description=chunk.description,
                ))
        chunk_rows.sort(key=lambda c: c.chunk_index)
        return VLMOutput(
            event_id=job.event_id, event_type=job.event_type, zone_id=job.zone_id,
            is_fight=job.is_fight, is_fall=job.is_fall, is_abandoned_object=job.is_abandoned_object,
            status=OutputStatus.OK,
            description=self.format_timestamped_description(segments),
            segments=segments, chunks=chunk_rows, model_version=self.model_version, error=None, metadata=meta,
        )

    def build_error(
        self,
        event_id: str,
        error_reason: str,
        meta: ProcessingMetadata,
        event_type: EventType = EventType.NORMAL_SCENE,
        zone_id: Optional[str] = None,
    ) -> VLMOutput:
        return VLMOutput(
            event_id=event_id, event_type=event_type, zone_id=zone_id,
            is_fight=False, is_fall=False, is_abandoned_object=False,
            status=OutputStatus.ERROR, description=None, segments=[], chunks=[],
            model_version=self.model_version, error=(error_reason or "Unknown error").strip() or "Unknown error",
            metadata=meta,
        )

    # ------------------------------------------------------------------ formatting
    @classmethod
    def format_timestamped_description(cls, segments: list[SegmentSummary]) -> str:
        lines = []
        for seg in segments:
            prefix = cls.format_time_range(seg.start_s, seg.end_s)
            lines.append(f"{prefix} {seg.summary_text}" if prefix else seg.summary_text)
        return "\n".join(lines)

    @staticmethod
    def format_time_range(start_s: Optional[float], end_s: Optional[float]) -> str:
        if start_s is None or end_s is None:
            return ""
        return f"[{start_s:.1f}s - {end_s:.1f}s]"
