"""Central Spine - VLMWorkerEngine: wires Layers 2-12 once and runs one job per handle() call.

Unified Error Boundary (docs/layers/layer-00-worker-engine.md section 3):

=====================================  ==================  =====================
Outcome                                Layer 12 sends      Disposition (Layer 1)
=====================================  ==================  =====================
success                                OK                  ACK (or NACK_REQUEUE)
PoisonMessageError                     nothing             REJECT_DLQ
DomainError (incl. config 4xx)         DOMAIN_ERROR        ACK
InferenceInfraError, retries left      nothing             PAUSE_AND_NACK
InferenceInfraError, final attempt     INFRA_ERROR         ACK
publish failed                         -                   NACK_REQUEUE
=====================================  ==================  =====================
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ..config.worker_config import WorkerConfig
from ..domain.enums import EngineDisposition, EventType, OutputStatus, ResponseSignal, ResponseType
from ..domain.exceptions import (
    DomainError,
    InferenceConfigError,
    InferenceInfraError,
    InputContractError,
    PoisonMessageError,
)
from ..domain.models import (
    ChunkDescription,
    GroupSummary,
    LoadedVideoClip,
    ProcessingMetadata,
    RawMessage,
    VLMInput,
    VLMOutput,
)
from ..inference.base import InferenceClient
from ..inference.factory import InferenceClientFactory
from ..media.loader import LocalDiskMediaLoader, MediaLoader
from ..merging.merger import ChunkMerger
from ..merging.scorer import BertScoreCpuScorer, SimilarityScorer
from ..output.assembler import OutputAssembler, build_model_version, utc_now_iso
from ..preprocessing.preprocessors import MediaPreprocessorFactory
from ..prompts.builders import PROMPT_VERSION, PromptFactory
from ..sender.base import ResultSender
from ..sender.factory import ResultSenderFactory
from ..services.describer.service import ChunkDescriptionService
from ..services.summarizer.service import GroupSummarizationService
from ..validation.input_validator import InputValidator
from ..validation.output_validator import OutputValidator

log = logging.getLogger(__name__)


@dataclass
class JobTelemetry:
    """Per-job accumulator for ProcessingMetadata (filled as the pipeline progresses)."""

    start: float = field(default_factory=time.perf_counter)
    clip_duration_s: Optional[float] = None
    total_chunks: int = 0
    merged_groups: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    def add_descriptions(self, items: list[ChunkDescription]) -> None:
        for item in items:
            self.prompt_tokens += item.prompt_tokens
            self.completion_tokens += item.completion_tokens
            self.cost_usd += item.estimated_cost_usd

    def add_summaries(self, items: list[GroupSummary]) -> None:
        for item in items:
            self.prompt_tokens += item.prompt_tokens
            self.completion_tokens += item.completion_tokens
            self.cost_usd += item.estimated_cost_usd

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.start) * 1000.0


class VLMWorkerEngine:
    def __init__(
        self,
        config: WorkerConfig,
        input_validator: InputValidator,
        media_loader: MediaLoader,
        preprocessor_factory: MediaPreprocessorFactory,
        vision_client: InferenceClient,
        summary_client: InferenceClient,
        chunk_describer: ChunkDescriptionService,
        chunk_merger: ChunkMerger,
        group_summarizer: GroupSummarizationService,
        output_assembler: OutputAssembler,
        output_validator: OutputValidator,
        result_sender: ResultSender,
        run_blocking: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.config = config
        self.input_validator = input_validator
        self.media_loader = media_loader
        self.preprocessor_factory = preprocessor_factory
        self.vision_client = vision_client
        self.summary_client = summary_client
        self.chunk_describer = chunk_describer
        self.chunk_merger = chunk_merger
        self.group_summarizer = group_summarizer
        self.output_assembler = output_assembler
        self.output_validator = output_validator
        self.result_sender = result_sender
        # CPU-heavy steps (PyAV decode, JPEG encode, BERTScore) run in a worker thread so the
        # event loop keeps AMQP heartbeats alive during long jobs.
        self._run_blocking = run_blocking or asyncio.to_thread

    # ------------------------------------------------------------------ wiring
    @classmethod
    def from_config(
        cls,
        config: WorkerConfig,
        mq_channel: Any = None,
        *,
        channel_provider: Optional[Callable[[], Any]] = None,
        scorer: Optional[SimilarityScorer] = None,
        vision_client: Optional[InferenceClient] = None,
        summary_client: Optional[InferenceClient] = None,
        result_sender: Optional[ResultSender] = None,
    ) -> "VLMWorkerEngine":
        """Build every layer exactly once (BERTScore is preloaded here, on CPU)."""
        if vision_client is None or summary_client is None:
            created_vision, created_summary = InferenceClientFactory.create_pair(config.vision_inference,
                                                                                config.summary_inference)
            vision_client = vision_client or created_vision
            summary_client = summary_client or created_summary
        prompts = PromptFactory()
        model_version = build_model_version(config.vision_inference.model_name,
                                            config.summary_inference.model_name, PROMPT_VERSION)
        return cls(
            config=config,
            input_validator=InputValidator(),
            media_loader=LocalDiskMediaLoader(config.storage),
            preprocessor_factory=MediaPreprocessorFactory(config.preprocessing),
            vision_client=vision_client,
            summary_client=summary_client,
            chunk_describer=ChunkDescriptionService(prompts, vision_client),
            chunk_merger=ChunkMerger(config.merging, scorer or BertScoreCpuScorer(config.merging)),
            group_summarizer=GroupSummarizationService(config.summarization, prompts, summary_client),
            output_assembler=OutputAssembler(model_version),
            output_validator=OutputValidator(),
            result_sender=result_sender or ResultSenderFactory.create(
                config.sender, mq_channel, rabbitmq_url=config.queue.rabbitmq_url, channel_provider=channel_provider),
        )

    async def health_check(self) -> bool:
        healthy = await self.vision_client.health_check()
        if healthy and self.summary_client is not self.vision_client:
            healthy = await self.summary_client.health_check()
        return healthy

    async def close(self) -> None:
        await self.vision_client.close()
        if self.summary_client is not self.vision_client:
            await self.summary_client.close()
        await self.result_sender.close()

    # ------------------------------------------------------------------ per job
    async def handle(self, msg: RawMessage) -> EngineDisposition:
        telemetry = JobTelemetry()
        try:
            job = self.input_validator.validate(msg.body)
        except PoisonMessageError as exc:
            log.error("poison message rejected to DLQ", extra={"delivery_tag": msg.delivery_tag, "reason": exc.reason})
            return EngineDisposition.REJECT_DLQ
        except InputContractError as exc:
            event_type, zone_id = _salvage_echo_fields(exc.raw_data)
            return await self._send_error(exc.event_id, event_type, zone_id, exc.reason,
                                          ResponseType.DOMAIN_ERROR, telemetry, msg.correlation_id)

        log.info("job started", extra={"event_id": job.event_id, "event_type": job.event_type.value,
                                       "delivery_count": msg.delivery_count})
        try:
            output = await self.run_pipeline(job, telemetry)
        except InferenceInfraError as exc:
            final_attempt = msg.delivery_count >= self.config.queue.max_delivery_attempts - 1
            if not final_attempt:
                log.warning("transient inference error; pausing and requeueing",
                            extra={"event_id": job.event_id, "delivery_count": msg.delivery_count, "error": str(exc)})
                return EngineDisposition.PAUSE_AND_NACK
            log.error("inference still failing on final attempt", extra={"event_id": job.event_id, "error": str(exc)})
            return await self._send_error(job.event_id, job.event_type, job.zone_id,
                                          f"Inference unavailable after {msg.delivery_count + 1} attempts: {exc}",
                                          ResponseType.INFRA_ERROR, telemetry, msg.correlation_id)
        except DomainError as exc:
            # provider errors carry "[VLLM] ... (HTTP 401)" in str(exc): keep that context for the Backend
            reason = str(exc) if isinstance(exc, InferenceConfigError) else exc.reason
            log.warning("domain error", extra={"event_id": job.event_id, "error": reason})
            return await self._send_error(job.event_id, job.event_type, job.zone_id, reason,
                                          ResponseType.DOMAIN_ERROR, telemetry, msg.correlation_id)
        except Exception as exc:  # unexpected bug: report once instead of redelivering forever
            log.exception("unexpected pipeline failure", extra={"event_id": job.event_id})
            return await self._send_error(job.event_id, job.event_type, job.zone_id,
                                          f"Internal worker error: {type(exc).__name__}: {exc}",
                                          ResponseType.DOMAIN_ERROR, telemetry, msg.correlation_id)

        validated = self.output_validator.validate(output, job.event_id, job.event_type)
        response_type = ResponseType.OK if validated.status is OutputStatus.OK else ResponseType.DOMAIN_ERROR
        return await self.send_and_map_signal(validated, response_type, msg.correlation_id)

    async def run_pipeline(self, job: VLMInput, telemetry: Optional[JobTelemetry] = None) -> VLMOutput:
        telemetry = telemetry or JobTelemetry()
        media = await self._run_blocking(self.media_loader.load, job)                       # Layer 3
        if isinstance(media, LoadedVideoClip):
            telemetry.clip_duration_s = media.duration_s
        chunks = await self._run_blocking(self.preprocessor_factory.preprocess, media, job)  # Layer 4
        telemetry.total_chunks = len(chunks)
        descriptions = await self.chunk_describer.describe_all(chunks, job)                 # Layers 5-8
        telemetry.add_descriptions(descriptions)
        groups = await self._run_blocking(self.chunk_merger.merge, descriptions)            # Layer 9
        telemetry.merged_groups = len(groups)
        summaries = await self.group_summarizer.summarize_all(groups, job)                  # Layers 5-7, 10
        telemetry.add_summaries(summaries)
        meta = self.build_metadata(telemetry)
        output = self.output_assembler.build_success(job, groups, summaries, meta)          # Layer 11
        log.info("job finished", extra={"event_id": job.event_id, "chunks": telemetry.total_chunks,
                                        "groups": telemetry.merged_groups, "latency_ms": round(meta.total_latency_ms, 1),
                                        "cost_usd": meta.total_estimated_cost_usd})
        return output

    # ------------------------------------------------------------------ helpers
    def build_metadata(self, telemetry: JobTelemetry) -> ProcessingMetadata:
        v, s = self.config.vision_inference, self.config.summary_inference
        return ProcessingMetadata(
            vision_provider=v.provider_type.value, vision_model=v.model_name,
            summary_provider=s.provider_type.value, summary_model=s.model_name,
            prompt_version=PROMPT_VERSION, clip_duration_s=telemetry.clip_duration_s,
            total_chunks=telemetry.total_chunks, merged_groups=telemetry.merged_groups,
            merge_threshold=self.config.merging.similarity_threshold,
            total_prompt_tokens=telemetry.prompt_tokens, total_completion_tokens=telemetry.completion_tokens,
            total_latency_ms=round(telemetry.elapsed_ms(), 1),
            total_estimated_cost_usd=round(telemetry.cost_usd, 10),
            processed_at_utc=utc_now_iso(),
        )

    async def _send_error(self, event_id: str, event_type: Optional[EventType], zone_id: Optional[str], reason: str,
                          response_type: ResponseType, telemetry: JobTelemetry,
                          correlation_id: Optional[str]) -> EngineDisposition:
        event_type = event_type or EventType.NORMAL_SCENE
        output = self.output_assembler.build_error(event_id, reason, self.build_metadata(telemetry), event_type, zone_id)
        validated = self.output_validator.validate(output, event_id, event_type)
        return await self.send_and_map_signal(validated, response_type, correlation_id)

    async def send_and_map_signal(self, output: VLMOutput, response_type: ResponseType,
                                  correlation_id: Optional[str]) -> EngineDisposition:
        receipt = await self.result_sender.send(output, response_type, correlation_id)        # Layer 12
        if receipt.signal is ResponseSignal.PUBLISHED_ACK:
            return EngineDisposition.ACK
        if receipt.signal is ResponseSignal.PUBLISH_FAILED_RETRY:
            log.warning("result not persisted; job will be redelivered", extra={"event_id": output.event_id,
                                                                                 "detail": receipt.error_detail})
            return EngineDisposition.NACK_REQUEUE
        # SERIALIZATION_FAILED: never publish corrupt bytes. Try one minimal error result so the
        # Backend does not wait forever; if even that fails, dead-letter the job for inspection.
        log.error("serialization failed; sending minimal error result", extra={"event_id": output.event_id})
        if output.status is OutputStatus.OK or response_type is ResponseType.OK:
            fallback = self.output_assembler.build_error(
                output.event_id, "Internal serialization failure while publishing the result",
                output.metadata, output.event_type, output.zone_id)
            retry = await self.result_sender.send(fallback, ResponseType.DOMAIN_ERROR, correlation_id)
            if retry.signal is ResponseSignal.PUBLISHED_ACK:
                return EngineDisposition.ACK
            if retry.signal is ResponseSignal.PUBLISH_FAILED_RETRY:
                return EngineDisposition.NACK_REQUEUE
        return EngineDisposition.REJECT_DLQ


def _salvage_echo_fields(raw: dict[str, Any]) -> tuple[Optional[EventType], Optional[str]]:
    """Best-effort echo of event_type / zone_id for a contract-error result."""
    event_type = None
    value = raw.get("event_type")
    if isinstance(value, str):
        try:
            event_type = EventType(value.strip().lower())
        except ValueError:
            event_type = None
    zone = raw.get("zone_id")
    zone_id = zone.strip() if isinstance(zone, str) and zone.strip() else None
    return event_type, zone_id
