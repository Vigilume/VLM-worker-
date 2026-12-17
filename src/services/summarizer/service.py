"""Layer 10 - Group Summarization Service (Pass 2, strictly sequential text-only calls)."""
from __future__ import annotations

import logging

from ...config.worker_config import SummarizationConfig
from ...domain.exceptions import GroupSummarizationError, PromptBuildError
from ...domain.models import ChunkGroup, GroupSummary, VLMInput
from ...inference.base import InferenceClient
from ...prompts.builders import PromptFactory
from ..text_cleaning import clean_model_text

log = logging.getLogger(__name__)


class GroupSummarizationService:
    def __init__(self, config: SummarizationConfig, prompt_factory: PromptFactory, summary_client: InferenceClient) -> None:
        self.config = config
        self.prompt_factory = prompt_factory
        self.summary_client = summary_client

    async def summarize_all(self, groups: list[ChunkGroup], job: VLMInput) -> list[GroupSummary]:
        if not groups:
            raise GroupSummarizationError(job.event_id, -1, "No chunk groups to summarize")
        summaries: list[GroupSummary] = []
        for group in sorted(groups, key=lambda g: g.group_index):  # strictly sequential, fail-fast
            if group.chunk_count == 1 and not self.config.summarize_single_chunk_groups:
                summaries.append(self.pass_through_group(group))
            else:
                summaries.append(await self.summarize_single_group(group, job))
        return summaries

    async def summarize_single_group(self, group: ChunkGroup, job: VLMInput) -> GroupSummary:
        try:
            prompt = self.prompt_factory.get_summary_builder().build(group, job.zone_id)
        except PromptBuildError as exc:
            raise GroupSummarizationError(job.event_id, group.group_index, exc.reason) from exc
        response = await self.summary_client.generate_text(prompt)
        text = clean_model_text(response.raw_text)
        if not text:
            raise GroupSummarizationError(
                job.event_id, group.group_index,
                f"Empty summary returned for group {group.group_index} (finish_reason={response.finish_reason})")
        log.info("group summarized", extra={"event_id": job.event_id, "group_index": group.group_index,
                                            "chunks": group.chunk_count, "latency_ms": round(response.latency_ms, 1)})
        return GroupSummary(
            group_index=group.group_index, event_type=group.event_type, start_s=group.start_s, end_s=group.end_s,
            chunk_count=group.chunk_count, summary_text=text, was_summarized_by_llm=True,
            thinking_text=response.thinking_text, prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens, latency_ms=response.latency_ms,
            estimated_cost_usd=response.estimated_cost_usd,
        )

    @staticmethod
    def pass_through_group(group: ChunkGroup) -> GroupSummary:
        return GroupSummary(
            group_index=group.group_index, event_type=group.event_type, start_s=group.start_s, end_s=group.end_s,
            chunk_count=group.chunk_count, summary_text=group.chunks[0].description, was_summarized_by_llm=False,
        )
