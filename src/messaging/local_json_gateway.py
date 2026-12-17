"""LocalJsonQueueGateway - local development ingress without RabbitMQ.

``LOCAL_JOBS_FILE`` may contain a JSON array of jobs, ``{"jobs": [...]}`` or a single job
object. A string entry is delivered verbatim as the raw body (handy for poison tests).
Rejected (poison) messages are appended to ``LOCAL_DLQ_FILE`` as JSON lines.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from ..config.worker_config import QueueConfig
from ..domain.models import RawMessage
from .gateway import InMemoryQueueGateway

log = logging.getLogger(__name__)


class LocalJsonQueueGateway(InMemoryQueueGateway):
    def __init__(self, config: QueueConfig, dlq_file: Optional[Path] = None) -> None:
        super().__init__()
        self.config = config
        self.dlq_file = Path(dlq_file) if dlq_file else None
        self._loaded = False

    async def connect(self) -> None:
        path = self.config.local_jobs_file
        if path is None:
            raise FileNotFoundError("LOCAL_JOBS_FILE is not configured")
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"LOCAL_JOBS_FILE not found: {path}")
        jobs = self._read_jobs(path)
        for index, job in enumerate(jobs):
            body = job if isinstance(job, str) else json.dumps(job, ensure_ascii=False)
            self.push(body, message_id=f"local-{index}")
        self._loaded = True
        log.info("local jobs loaded", extra={"file": str(path), "jobs": len(jobs)})

    async def verify_jobs_queue(self) -> None:
        if not self._loaded:
            raise RuntimeError("Local jobs file has not been loaded (call connect() first)")

    @staticmethod
    def _read_jobs(path: Path) -> list[Any]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"LOCAL_JOBS_FILE is not valid JSON: {exc}") from exc
        if isinstance(data, dict) and isinstance(data.get("jobs"), list):
            return data["jobs"]
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return [data]
        raise ValueError("LOCAL_JOBS_FILE must contain a JSON array, an object, or {'jobs': [...]}")

    async def ack(self, delivery_tag: int) -> None:
        await super().ack(delivery_tag)
        log.info("local job acked", extra={"delivery_tag": delivery_tag})

    def _on_dead_letter(self, msg: RawMessage) -> None:
        log.error("local job rejected to DLQ", extra={"delivery_tag": msg.delivery_tag})
        if self.dlq_file is None:
            return
        try:
            self.dlq_file.parent.mkdir(parents=True, exist_ok=True)
            with self.dlq_file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"delivery_tag": msg.delivery_tag, "message_id": msg.message_id,
                                         "body": msg.body.decode("utf-8", errors="replace")}) + "\n")
        except OSError as exc:  # pragma: no cover - disk full etc.
            log.error("could not write local DLQ file", extra={"error": str(exc)})
