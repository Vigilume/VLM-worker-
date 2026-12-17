"""Exception hierarchy used by the Unified Error Boundary in VLMWorkerEngine.

Three families:
* ``PoisonMessageError``      -> no event_id, cannot correlate -> REJECT_DLQ
* ``DomainError`` subclasses  -> permanent, publish status="error" (DOMAIN_ERROR) + ACK
* ``InferenceInfraError``     -> transient, PAUSE_AND_NACK or INFRA_ERROR on the final attempt
"""
from __future__ import annotations

from typing import Any


class VLMWorkerError(Exception):
    """Base class of every worker exception."""


class ConfigError(VLMWorkerError):
    """Invalid or missing .env configuration (raised at startup only)."""


class PoisonMessageError(VLMWorkerError):
    """Message cannot be decoded or carries no usable event_id (Layer 2)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class DomainError(VLMWorkerError):
    """Permanent, non-retryable job failure with a known event_id."""

    def __init__(self, event_id: str, reason: str) -> None:
        super().__init__(reason)
        self.event_id = event_id
        self.reason = reason


class InputContractError(DomainError):
    """event_id is valid but the rest of the input contract is not (Layer 2)."""

    def __init__(
        self,
        event_id: str,
        reason: str,
        field_errors: list[str] | None = None,
        raw_data: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(event_id, reason)
        self.field_errors = list(field_errors or [])
        self.raw_data = dict(raw_data or {})


class MediaDomainError(DomainError):
    """Missing, unsafe, unreadable or corrupt media (Layers 3 and 4)."""

    def __init__(self, event_id: str, reason: str, failed_path: str | None = None) -> None:
        super().__init__(event_id, reason)
        self.failed_path = failed_path


class UnknownEventTypeError(DomainError):
    """No Pass 1 prompt head is registered for the event type (Layer 5)."""

    def __init__(self, event_type: str, event_id: str = "") -> None:
        super().__init__(event_id, f"No prompt head registered for event_type '{event_type}'")
        self.event_type = event_type


class PromptBuildError(DomainError):
    """A prompt could not be built (e.g. empty ChunkGroup) (Layer 5)."""


class ChunkDescriptionError(DomainError):
    """Pass 1 produced an unusable description (Layer 8)."""

    def __init__(self, event_id: str, chunk_index: int, reason: str) -> None:
        super().__init__(event_id, reason)
        self.chunk_index = chunk_index


class GroupSummarizationError(DomainError):
    """Pass 2 produced an unusable summary (Layer 10)."""

    def __init__(self, event_id: str, group_index: int, reason: str) -> None:
        super().__init__(event_id, reason)
        self.group_index = group_index


class _InferenceError(VLMWorkerError):
    def __init__(self, provider: str, reason: str, status_code: int | None = None) -> None:
        # Call Exception.__init__ directly: InferenceConfigError also inherits DomainError, whose
        # __init__ has a different signature, so a cooperative super() call would break.
        Exception.__init__(self, f"[{provider}] {reason}" + (f" (HTTP {status_code})" if status_code else ""))
        self.provider = provider
        self.reason = reason
        self.status_code = status_code


class InferenceInfraError(_InferenceError):
    """Transient: timeout, connection error, HTTP 5xx or 429 (Layer 6)."""


class InferenceConfigError(_InferenceError, DomainError):
    """Permanent: HTTP 400/401/403/404, missing API key, unsupported provider (Layer 6)."""

    def __init__(self, provider: str, reason: str, status_code: int | None = None, event_id: str = "") -> None:
        _InferenceError.__init__(self, provider, reason, status_code)
        self.event_id = event_id


class OutputContractError(VLMWorkerError):
    """Internal bug: an assembled VLMOutput violates the output contract (Layer 11)."""

    def __init__(self, event_id: str, reason: str) -> None:
        super().__init__(reason)
        self.event_id = event_id
        self.reason = reason
