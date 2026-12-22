"""Layer 12 - ResultSender interface and the shared JSON serializer."""
from __future__ import annotations

import abc
import json
from typing import Any, Optional

from ..domain.enums import OutputStatus, ResponseType
from ..domain.models import SendReceipt, VLMOutput

# Key order of the published JSON (matches docs/VLM_CONTRACT.md section 2.A)
_KEY_ORDER = ("event_id", "event_type", "zone_id", "is_fight", "is_fall", "is_abandoned_object", "status",
              "response_type", "description", "segments", "chunks", "model_version", "error", "metadata")


class SerializationError(ValueError):
    """The output could not be turned into consistent JSON bytes."""


def serialize_output(output: VLMOutput, response_type: ResponseType) -> bytes:
    """Serialize a validated VLMOutput + its ResponseType into UTF-8 JSON bytes."""
    expected_status = OutputStatus.OK if response_type is ResponseType.OK else OutputStatus.ERROR
    if output.status is not expected_status:
        raise SerializationError(
            f"response_type={response_type.value} does not match status={output.status.value}")
    data: dict[str, Any] = output.model_dump(mode="json")
    data["response_type"] = response_type.value
    ordered = {key: data[key] for key in _KEY_ORDER if key in data}
    ordered.update({k: v for k, v in data.items() if k not in ordered})
    return json.dumps(ordered, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


class ResultSender(abc.ABC):
    @abc.abstractmethod
    async def send(self, output: VLMOutput, response_type: ResponseType, correlation_id: Optional[str] = None) -> SendReceipt:
        """Deliver the result and report whether it is safe to ACK the job."""

    async def close(self) -> None:  # pragma: no cover - default no-op
        return None
