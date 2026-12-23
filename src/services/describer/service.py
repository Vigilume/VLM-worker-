"""Layer 8 - Chunk Description Service (Pass 1, strictly sequential multimodal calls)."""
from __future__ import annotations

import json
import logging
import re

from ...domain.enums import EventType
from ...domain.exceptions import ChunkDescriptionError, UnknownEventTypeError
from ...domain.models import ChunkDescription, MediaChunk, PromptSpec, VLMInput
from ...inference.base import InferenceClient, split_thinking
from ...prompts.builders import PromptFactory
from ..text_cleaning import clean_model_text

log = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_EVENT_TYPE_ALIASES: dict[str, EventType] = {
    "fight": EventType.FIGHT,
    "fall": EventType.FALL,
    "abandoned_object": EventType.ABANDONED_OBJECT,
    "abandoned": EventType.ABANDONED_OBJECT,
    "normal_scene": EventType.NORMAL_SCENE,
    "normal": EventType.NORMAL_SCENE,
}


def normalize_chunk_event_type(raw_value: object, default: EventType) -> EventType:
    """Map a model-emitted event_type string to EventType, falling back to ``default``."""
    if not isinstance(raw_value, str):
        return default
    return _EVENT_TYPE_ALIASES.get(raw_value.strip().lower(), default)


def parse_chunk_response(raw_text: str, default_event_type: EventType) -> tuple[EventType, str]:
    """Parse Pass 1 JSON ``{"event_type", "description"}`` with graceful plain-text fallback."""
    _, text = split_thinking(raw_text or "")
    stripped = _FENCE_RE.sub("", text.strip()).strip()
    data = None
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
        except ValueError:
            data = None
    if data is None:
        match = _JSON_OBJ_RE.search(stripped)
        if match:
            try:
                data = json.loads(match.group(0))
            except ValueError:
                data = None

    if isinstance(data, dict) and ("description" in data or "event_type" in data):
        event_type = normalize_chunk_event_type(data.get("event_type"), default_event_type)
        raw_desc = data.get("description")
        description = clean_model_text(str(raw_desc)) if raw_desc is not None else ""
        return event_type, description

    return default_event_type, clean_model_text(raw_text)


class ChunkDescriptionService:
    def __init__(self, prompt_factory: PromptFactory, inference_client: InferenceClient) -> None:
        self.prompt_factory = prompt_factory
        self.inference_client = inference_client

    async def describe_all(self, chunks: list[MediaChunk], job: VLMInput) -> list[ChunkDescription]:
        if not chunks:
            raise ChunkDescriptionError(job.event_id, -1, "No media chunks to describe")
        try:
            prompt = self.prompt_factory.get_chunk_builder(job.event_type).build(job)  # once per job
        except UnknownEventTypeError as exc:
            exc.event_id = job.event_id
            raise
        results: list[ChunkDescription] = []
        for chunk in sorted(chunks, key=lambda c: c.chunk_index):  # strictly sequential, fail-fast
            results.append(await self.describe_single_chunk(chunk, prompt, job))
        return results

    async def describe_single_chunk(self, chunk: MediaChunk, prompt: PromptSpec, job: VLMInput) -> ChunkDescription:
        if not chunk.frames_jpeg:
            raise ChunkDescriptionError(job.event_id, chunk.chunk_index, f"Chunk {chunk.chunk_index} has no frames")
        response = await self.inference_client.generate_vision(chunk.frames_jpeg, prompt)
        chunk_event_type, description = parse_chunk_response(response.raw_text, job.event_type)
        if not description:
            raise ChunkDescriptionError(
                job.event_id, chunk.chunk_index,
                f"Empty description returned for chunk {chunk.chunk_index} "
                f"(finish_reason={response.finish_reason})")
        log.info("chunk described", extra={"event_id": job.event_id, "chunk_index": chunk.chunk_index,
                                           "chunk_event_type": chunk_event_type.value,
                                           "frames": chunk.frame_count, "latency_ms": round(response.latency_ms, 1)})
        return ChunkDescription(
            chunk_index=chunk.chunk_index, start_s=chunk.start_s, end_s=chunk.end_s,
            event_type=chunk_event_type, description=description, thinking_text=response.thinking_text,
            prompt_tokens=response.prompt_tokens, completion_tokens=response.completion_tokens,
            latency_ms=response.latency_ms, estimated_cost_usd=response.estimated_cost_usd,
        )

    @staticmethod
    def clean_description(raw_text: str) -> str:
        return clean_model_text(raw_text)
