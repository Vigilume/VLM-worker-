"""LocalFileResultSender - local development delivery: one pretty JSON file per event."""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Optional

from ..config.worker_config import SenderConfig
from ..domain.enums import ResponseSignal, ResponseType
from ..domain.models import SendReceipt, VLMOutput
from .base import ResultSender, serialize_output

log = logging.getLogger(__name__)
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_filename(event_id: str) -> str:
    name = _UNSAFE.sub("_", event_id).strip("._") or "event"
    return name[:200]


class LocalFileResultSender(ResultSender):
    def __init__(self, config: SenderConfig) -> None:
        self.config = config
        self.output_dir = Path(config.local_output_dir)

    async def send(self, output: VLMOutput, response_type: ResponseType, correlation_id: Optional[str] = None) -> SendReceipt:
        target = self.output_dir / f"{safe_filename(output.event_id)}.json"
        try:
            payload = serialize_output(output, response_type)
        except (ValueError, TypeError) as exc:
            log.error("result serialization failed", extra={"event_id": output.event_id, "error": str(exc)})
            return SendReceipt(output.event_id, response_type, ResponseSignal.SERIALIZATION_FAILED, 0, str(target), str(exc))
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            pretty = json.dumps(json.loads(payload), ensure_ascii=False, indent=2) + "\n"
            tmp = target.with_suffix(".json.tmp")
            with tmp.open("w", encoding="utf-8") as handle:
                handle.write(pretty)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, target)  # atomic on the same filesystem
        except OSError as exc:
            log.error("local result write failed", extra={"event_id": output.event_id, "error": str(exc)})
            return SendReceipt(output.event_id, response_type, ResponseSignal.PUBLISH_FAILED_RETRY, len(payload),
                               str(target), str(exc))
        log.info("result written", extra={"event_id": output.event_id, "response_type": response_type.value,
                                          "path": str(target), "bytes": len(payload)})
        return SendReceipt(output.event_id, response_type, ResponseSignal.PUBLISHED_ACK, len(payload), str(target))
