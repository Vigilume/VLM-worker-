"""Shared enumerations used across all 12 layers."""
from __future__ import annotations

from enum import Enum


class EventType(str, Enum):
    """Detected event category (Layer 2 input contract)."""

    FIGHT = "fight"
    FALL = "fall"
    ABANDONED_OBJECT = "abandoned_object"
    NORMAL_SCENE = "normal_scene"


class MediaKind(str, Enum):
    """Discriminator for Layer 3 output descriptors."""

    VIDEO = "VIDEO"
    IMAGES = "IMAGES"


class ProviderType(str, Enum):
    """Inference providers supported by Layer 6."""

    VLLM = "VLLM"
    GEMINI = "GEMINI"


class QueueMode(str, Enum):
    """Layer 1 ingress mode (QUEUE_MODE)."""

    RABBITMQ = "rabbitmq"
    LOCAL_JSON = "local_json"


class SenderMode(str, Enum):
    """Layer 12 delivery mode (RESULT_SENDER_MODE)."""

    RABBITMQ = "rabbitmq"
    LOCAL_FILE = "local_file"


class EngineDisposition(str, Enum):
    """What Layer 1 must do with the original vlm.jobs delivery."""

    ACK = "ACK"
    PAUSE_AND_NACK = "PAUSE_AND_NACK"
    NACK_REQUEUE = "NACK_REQUEUE"
    REJECT_DLQ = "REJECT_DLQ"


class ResponseType(str, Enum):
    """Classification of the published VLMOutput (Layer 12)."""

    OK = "ok"
    DOMAIN_ERROR = "domain_error"
    INFRA_ERROR = "infra_error"


class ResponseSignal(str, Enum):
    """Delivery outcome returned by Layer 12 to the Engine."""

    PUBLISHED_ACK = "published_ack"
    PUBLISH_FAILED_RETRY = "publish_failed_retry"
    SERIALIZATION_FAILED = "serialization_failed"


class OutputStatus(str, Enum):
    """Terminal status of a job inside VLMOutput."""

    OK = "ok"
    ERROR = "error"


class PromptKind(str, Enum):
    """Which pass a PromptSpec belongs to (Layer 5)."""

    CHUNK_DESCRIPTION = "CHUNK_DESCRIPTION"
    GROUP_SUMMARY = "GROUP_SUMMARY"
