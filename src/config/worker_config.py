"""WorkerConfig: the single .env file parsed once at startup into frozen typed sub-configs."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Optional, TypeVar

from ..domain.enums import ProviderType, QueueMode, SenderMode
from ..domain.exceptions import ConfigError

T = TypeVar("T")

DEFAULT_VISION_MODEL = "Qwen/Qwen3.5-27B"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


# --------------------------------------------------------------------------- sub-configs
@dataclass(frozen=True)
class QueueConfig:
    queue_mode: QueueMode = QueueMode.RABBITMQ
    rabbitmq_url: str = "amqp://guest:guest@localhost:5672/"
    jobs_queue: str = "vlm.jobs"
    local_jobs_file: Optional[Path] = None
    prefetch_count: int = 1
    max_delivery_attempts: int = 3
    health_poll_interval_s: float = 5.0
    startup_health_timeout_s: float = 0.0  # 0 = wait forever for the GPU at startup
    local_exit_when_done: bool = True
    local_dlq_file: Optional[Path] = Path("./outputs/dlq.jsonl")


@dataclass(frozen=True)
class StorageConfig:
    shared_storage_root: Path = Path("/shared/evidence")
    max_file_size_mb: int = 2048
    min_clip_duration_s: float = 0.1


@dataclass(frozen=True)
class PreprocessingConfig:
    chunk_duration_s: float = 3.0
    target_fps: float = 8.0
    min_tail_chunk_s: float = 0.5
    max_image_side: int = 896
    jpeg_quality: int = 92
    default_max_frames: int = 16
    max_frames_per_chunk: int = 32  # safety cap; keep <= VLLM_MAX_IMAGES


@dataclass(frozen=True)
class InferenceConfig:
    provider_type: ProviderType = ProviderType.VLLM
    model_name: str = DEFAULT_VISION_MODEL
    vllm_base_url: str = "http://localhost:8000"
    vllm_api_key: str = "EMPTY"
    gemini_api_key: Optional[str] = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    enable_thinking: bool = True
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    http_timeout_s: float = 180.0
    input_price_per_1m_tokens: float = 0.0
    output_price_per_1m_tokens: float = 0.0


@dataclass(frozen=True)
class MergingConfig:
    similarity_threshold: float = 0.30
    bertscore_lang: str = "en"
    bertscore_model_type: Optional[str] = None
    bertscore_num_layers: Optional[int] = None
    rescale_with_baseline: bool = True
    device: str = "cpu"
    batch_size: int = 16
    num_threads: Optional[int] = None
    max_chunks_per_group: Optional[int] = None


@dataclass(frozen=True)
class SummarizationConfig:
    summary_provider_type: Optional[ProviderType] = None
    summary_model_name: Optional[str] = None
    summary_input_price_per_1m_tokens: float = 0.0
    summary_output_price_per_1m_tokens: float = 0.0
    summarize_single_chunk_groups: bool = False


@dataclass(frozen=True)
class SenderConfig:
    sender_mode: SenderMode = SenderMode.RABBITMQ
    results_queue: str = "vlm.results"
    local_output_dir: Path = Path("./outputs/results")
    publish_timeout_s: float = 15.0


@dataclass(frozen=True)
class WorkerConfig:
    queue: QueueConfig = field(default_factory=QueueConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    vision_inference: InferenceConfig = field(default_factory=InferenceConfig)
    summary_inference: InferenceConfig = field(default_factory=InferenceConfig)
    merging: MergingConfig = field(default_factory=MergingConfig)
    summarization: SummarizationConfig = field(default_factory=SummarizationConfig)
    sender: SenderConfig = field(default_factory=SenderConfig)
    log_level: str = "INFO"
    log_format: str = "text"  # "text" or "json"

    # ------------------------------------------------------------------ factory
    @staticmethod
    def from_env(env_file: str | Path | None = ".env", environ: Mapping[str, str] | None = None) -> "WorkerConfig":
        """Parse configuration once at startup.

        ``environ`` (tests) bypasses both ``os.environ`` and the .env file.
        Otherwise the .env file (if present) is loaded without overriding real
        environment variables, so container/RunPod variables always win.
        """
        if environ is None:
            if env_file is not None and Path(env_file).is_file():
                try:
                    from dotenv import load_dotenv
                except ImportError as exc:  # pragma: no cover - dependency listed in requirements
                    raise ConfigError("python-dotenv is required to read .env files") from exc
                load_dotenv(env_file, override=False)
            environ = os.environ
        return _Parser(environ).build()


# --------------------------------------------------------------------------- parsing
class _Parser:
    _TRUE = {"1", "true", "yes", "y", "on"}
    _FALSE = {"0", "false", "no", "n", "off"}

    def __init__(self, env: Mapping[str, str]) -> None:
        self.env = env
        self.errors: list[str] = []

    # -- primitive readers -------------------------------------------------
    def raw(self, key: str) -> Optional[str]:
        value = self.env.get(key)
        if value is None:
            return None
        value = value.strip()
        return value or None

    def str_(self, key: str, default: Optional[str]) -> Optional[str]:
        value = self.raw(key)
        return default if value is None else value

    def _typed(self, key: str, default: T, cast: Callable[[str], T], kind: str) -> T:
        value = self.raw(key)
        if value is None:
            return default
        try:
            return cast(value)
        except (TypeError, ValueError):
            self.errors.append(f"{key}={value!r} is not a valid {kind}")
            return default

    def int_(self, key: str, default):
        return self._typed(key, default, int, "integer")

    def float_(self, key: str, default):
        return self._typed(key, default, float, "number")

    def bool_(self, key: str, default: bool) -> bool:
        value = self.raw(key)
        if value is None:
            return default
        low = value.lower()
        if low in self._TRUE:
            return True
        if low in self._FALSE:
            return False
        self.errors.append(f"{key}={value!r} is not a valid boolean (use true/false)")
        return default

    def opt_int(self, key: str) -> Optional[int]:
        value = self.raw(key)
        if value is None or value.lower() in {"none", "null"}:
            return None
        return self.int_(key, None)

    def enum_(self, key: str, enum_cls, default):
        value = self.raw(key)
        if value is None:
            return default
        for member in enum_cls:
            if value.lower() in {member.value.lower(), member.name.lower()}:
                return member
        allowed = ", ".join(m.value for m in enum_cls)
        self.errors.append(f"{key}={value!r} is not one of: {allowed}")
        return default

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.errors.append(message)

    # -- build -------------------------------------------------------------
    def build(self) -> WorkerConfig:
        queue = self._queue()
        storage = StorageConfig(
            shared_storage_root=Path(self.str_("SHARED_STORAGE_ROOT", "/shared/evidence")),
            max_file_size_mb=self.int_("MAX_FILE_SIZE_MB", 2048),
            min_clip_duration_s=self.float_("MIN_CLIP_DURATION_S", 0.1),
        )
        pre = PreprocessingConfig(
            chunk_duration_s=self.float_("CHUNK_DURATION_S", 3.0),
            target_fps=self.float_("TARGET_FPS", 8.0),
            min_tail_chunk_s=self.float_("MIN_TAIL_CHUNK_S", 0.5),
            max_image_side=self.int_("MAX_IMAGE_SIDE", 896),
            jpeg_quality=self.int_("JPEG_QUALITY", 92),
            default_max_frames=self.int_("DEFAULT_MAX_FRAMES", 16),
            max_frames_per_chunk=self.int_("MAX_FRAMES_PER_CHUNK", self.int_("VLLM_MAX_IMAGES", 32)),
        )
        vision, summary, summarization = self._inference()
        merging = MergingConfig(
            similarity_threshold=self.float_("MERGE_SIMILARITY_THRESHOLD", 0.30),
            bertscore_lang=self.str_("BERTSCORE_LANG", "en") or "en",
            bertscore_model_type=self.str_("BERTSCORE_MODEL_TYPE", None),
            bertscore_num_layers=self.opt_int("BERTSCORE_NUM_LAYERS"),
            rescale_with_baseline=self.bool_("BERTSCORE_RESCALE_WITH_BASELINE", True),
            device=self.str_("BERTSCORE_DEVICE", "cpu") or "cpu",
            batch_size=self.int_("BERTSCORE_BATCH_SIZE", 16),
            num_threads=self.opt_int("BERTSCORE_NUM_THREADS"),
            max_chunks_per_group=self.opt_int("MAX_CHUNKS_PER_GROUP"),
        )
        sender = SenderConfig(
            sender_mode=self.enum_("RESULT_SENDER_MODE", SenderMode, SenderMode.RABBITMQ),
            results_queue=self.str_("VLM_RESULTS_QUEUE", "vlm.results") or "vlm.results",
            local_output_dir=Path(self.str_("LOCAL_RESULTS_DIR", "./outputs/results") or "./outputs/results"),
            publish_timeout_s=self.float_("PUBLISH_TIMEOUT_S", 15.0),
        )
        log_format = (self.str_("LOG_FORMAT", "text") or "text").lower()
        cfg = WorkerConfig(
            queue=queue, storage=storage, preprocessing=pre,
            vision_inference=vision, summary_inference=summary,
            merging=merging, summarization=summarization, sender=sender,
            log_level=(self.str_("LOG_LEVEL", "INFO") or "INFO").upper(),
            log_format=log_format,
        )
        self._validate(cfg)
        if self.errors:
            raise ConfigError("Invalid worker configuration:\n  - " + "\n  - ".join(self.errors))
        return cfg

    def _queue(self) -> QueueConfig:
        local_file = self.str_("LOCAL_JOBS_FILE", None)
        return QueueConfig(
            queue_mode=self.enum_("QUEUE_MODE", QueueMode, QueueMode.RABBITMQ),
            rabbitmq_url=self.str_("RABBITMQ_URL", "amqp://guest:guest@localhost:5672/"),
            jobs_queue=self.str_("VLM_JOBS_QUEUE", "vlm.jobs") or "vlm.jobs",
            local_jobs_file=Path(local_file) if local_file else None,
            prefetch_count=self.int_("PREFETCH_COUNT", 1),
            max_delivery_attempts=self.int_("MAX_DELIVERY_ATTEMPTS", 3),
            health_poll_interval_s=self.float_("HEALTH_POLL_INTERVAL_S", 5.0),
            startup_health_timeout_s=self.float_("STARTUP_HEALTH_TIMEOUT_S", 0.0),
            local_exit_when_done=self.bool_("LOCAL_EXIT_WHEN_DONE", True),
            local_dlq_file=Path(self.str_("LOCAL_DLQ_FILE", "./outputs/dlq.jsonl") or "./outputs/dlq.jsonl"),
        )

    def _inference(self) -> tuple[InferenceConfig, InferenceConfig, SummarizationConfig]:
        vision_provider = self.enum_(
            "VISION_PROVIDER_TYPE", ProviderType, self.enum_("PROVIDER_TYPE", ProviderType, ProviderType.VLLM)
        )
        default_model = DEFAULT_GEMINI_MODEL if vision_provider is ProviderType.GEMINI else DEFAULT_VISION_MODEL
        common = dict(
            vllm_base_url=self.str_("VLLM_BASE_URL", "http://localhost:8000"),
            vllm_api_key=self.str_("VLLM_API_KEY", "EMPTY") or "EMPTY",
            gemini_api_key=self.str_("GEMINI_API_KEY", None),
            gemini_base_url=self.str_("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
            enable_thinking=self.bool_("ENABLE_THINKING", True),
            temperature=self.float_("TEMPERATURE", 0.0),
            max_tokens=self.opt_int("MAX_TOKENS"),
            http_timeout_s=self.float_("HTTP_TIMEOUT_S", 180.0),
        )
        vision = InferenceConfig(
            provider_type=vision_provider,
            model_name=self.str_("VISION_MODEL_NAME", self.str_("MODEL_NAME", default_model)),
            input_price_per_1m_tokens=self.float_("INPUT_PRICE_PER_1M_TOKENS", 0.0),
            output_price_per_1m_tokens=self.float_("OUTPUT_PRICE_PER_1M_TOKENS", 0.0),
            **common,
        )
        summary_provider = self.enum_("SUMMARY_PROVIDER_TYPE", ProviderType, None)
        summary_model = self.str_("SUMMARY_MODEL_NAME", None)
        s_in = self.raw("SUMMARY_INPUT_PRICE_PER_1M_TOKENS")
        s_out = self.raw("SUMMARY_OUTPUT_PRICE_PER_1M_TOKENS")
        if summary_provider is None and summary_model is None and s_in is None and s_out is None:
            summary = vision  # identical config -> the factory reuses the same client instance
        else:
            provider = summary_provider or vision.provider_type
            if summary_model is None:
                summary_model = vision.model_name if provider is vision.provider_type else (
                    DEFAULT_GEMINI_MODEL if provider is ProviderType.GEMINI else DEFAULT_VISION_MODEL)
            same_target = provider is vision.provider_type and summary_model == vision.model_name
            summary = InferenceConfig(
                provider_type=provider,
                model_name=summary_model,
                input_price_per_1m_tokens=self.float_(
                    "SUMMARY_INPUT_PRICE_PER_1M_TOKENS", vision.input_price_per_1m_tokens if same_target else 0.0),
                output_price_per_1m_tokens=self.float_(
                    "SUMMARY_OUTPUT_PRICE_PER_1M_TOKENS", vision.output_price_per_1m_tokens if same_target else 0.0),
                **common,
            )
        summarization = SummarizationConfig(
            summary_provider_type=summary.provider_type,
            summary_model_name=summary.model_name,
            summary_input_price_per_1m_tokens=summary.input_price_per_1m_tokens,
            summary_output_price_per_1m_tokens=summary.output_price_per_1m_tokens,
            summarize_single_chunk_groups=self.bool_("SUMMARIZE_SINGLE_CHUNK_GROUPS", False),
        )
        return vision, summary, summarization

    def _validate(self, c: WorkerConfig) -> None:
        q, p, m, s = c.queue, c.preprocessing, c.merging, c.sender
        self.check(q.prefetch_count >= 1, "PREFETCH_COUNT must be >= 1")
        self.check(q.max_delivery_attempts >= 1, "MAX_DELIVERY_ATTEMPTS must be >= 1")
        self.check(q.health_poll_interval_s > 0, "HEALTH_POLL_INTERVAL_S must be > 0")
        self.check(q.startup_health_timeout_s >= 0, "STARTUP_HEALTH_TIMEOUT_S must be >= 0")
        if q.queue_mode is QueueMode.LOCAL_JSON:
            self.check(q.local_jobs_file is not None, "LOCAL_JOBS_FILE is required when QUEUE_MODE=local_json")
        self.check(c.storage.max_file_size_mb > 0, "MAX_FILE_SIZE_MB must be > 0")
        self.check(c.storage.min_clip_duration_s >= 0, "MIN_CLIP_DURATION_S must be >= 0")
        self.check(p.chunk_duration_s > 0, "CHUNK_DURATION_S must be > 0")
        self.check(p.target_fps > 0, "TARGET_FPS must be > 0")
        self.check(0 <= p.min_tail_chunk_s < p.chunk_duration_s, "MIN_TAIL_CHUNK_S must be >= 0 and < CHUNK_DURATION_S")
        self.check(p.max_image_side >= 64, "MAX_IMAGE_SIDE must be >= 64")
        self.check(1 <= p.jpeg_quality <= 95, "JPEG_QUALITY must be between 1 and 95")
        self.check(p.default_max_frames >= 1, "DEFAULT_MAX_FRAMES must be >= 1")
        self.check(p.max_frames_per_chunk >= 1, "MAX_FRAMES_PER_CHUNK must be >= 1")
        self.check(0.0 <= m.similarity_threshold <= 1.0, "MERGE_SIMILARITY_THRESHOLD must be between 0 and 1")
        self.check(m.batch_size >= 1, "BERTSCORE_BATCH_SIZE must be >= 1")
        self.check(m.max_chunks_per_group is None or m.max_chunks_per_group >= 1, "MAX_CHUNKS_PER_GROUP must be >= 1")
        self.check(m.bertscore_num_layers is None or m.bertscore_num_layers >= 1, "BERTSCORE_NUM_LAYERS must be >= 1")
        self.check(s.publish_timeout_s > 0, "PUBLISH_TIMEOUT_S must be > 0")
        self.check(c.log_format in {"text", "json"}, "LOG_FORMAT must be 'text' or 'json'")
        for name, inf in (("vision", c.vision_inference), ("summary", c.summary_inference)):
            self.check(inf.http_timeout_s > 0, f"HTTP_TIMEOUT_S must be > 0 ({name})")
            self.check(0.0 <= inf.temperature <= 2.0, "TEMPERATURE must be between 0 and 2")
            self.check(inf.max_tokens is None or inf.max_tokens >= 1, "MAX_TOKENS must be >= 1")
            self.check(inf.input_price_per_1m_tokens >= 0 and inf.output_price_per_1m_tokens >= 0,
                       f"{name} token prices must be >= 0")
            if inf.provider_type is ProviderType.GEMINI:
                self.check(bool(inf.gemini_api_key), f"GEMINI_API_KEY is required when the {name} provider is GEMINI")
