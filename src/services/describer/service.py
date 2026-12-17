"""Layer 8 - Chunk Description Service (Pass 1, strictly sequential multimodal calls)."""
from __future__ import annotations

import logging

from ...domain.exceptions import ChunkDescriptionError, UnknownEventTypeError
from ...domain.models import ChunkDescription, MediaChunk, PromptSpec, VLMInput
from ...inference.base import InferenceClient
from ...prompts.builders import PromptFactory
from ..text_cleaning import clean_model_text

log = logging.getLogger(__name__)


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
        description = self.clean_description(response.raw_text)
        if not description:
            raise ChunkDescriptionError(
                job.event_id, chunk.chunk_index,
                f"Empty description returned for chunk {chunk.chunk_index} "
                f"(finish_reason={response.finish_reason})")
        log.info("chunk described", extra={"event_id": job.event_id, "chunk_index": chunk.chunk_index,
                                           "frames": chunk.frame_count, "latency_ms": round(response.latency_ms, 1)})
        return ChunkDescription(
            chunk_index=chunk.chunk_index, start_s=chunk.start_s, end_s=chunk.end_s,
            event_type=job.event_type, description=description, thinking_text=response.thinking_text,
            prompt_tokens=response.prompt_tokens, completion_tokens=response.completion_tokens,
            latency_ms=response.latency_ms, estimated_cost_usd=response.estimated_cost_usd,
        )

    @staticmethod
    def clean_description(raw_text: str) -> str:
        return clean_model_text(raw_text)
