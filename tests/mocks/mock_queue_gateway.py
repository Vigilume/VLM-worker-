"""MockQueueGateway - in-memory vlm.jobs double with quorum-queue style retry simulation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from src.domain.models import RawMessage
from src.messaging.gateway import InMemoryQueueGateway


class MockQueueGateway(InMemoryQueueGateway):
    def __init__(self, fail_verify: bool = False) -> None:
        super().__init__()
        self.fail_verify = fail_verify
        self.connected = False

    async def connect(self) -> None:
        self.connected = True
        self.events.append(("connect", 0))

    async def verify_jobs_queue(self) -> None:
        self.events.append(("verify", 0))
        if self.fail_verify:
            raise RuntimeError("NOT_FOUND - no queue 'vlm.jobs' in vhost '/'")

    def push_job(self, job: dict | bytes | str, message_id: Optional[str] = None,
                 correlation_id: Optional[str] = None, delivery_count: int = 0) -> int:
        body = job if isinstance(job, (bytes, str)) else json.dumps(job)
        return self.push(body, message_id=message_id, correlation_id=correlation_id, delivery_count=delivery_count)

    def push_jobs_from_json_file(self, path: str | Path) -> list[int]:
        data: Any = json.loads(Path(path).read_text(encoding="utf-8"))
        return [self.push_job(job) for job in (data if isinstance(data, list) else [data])]

    def get_acked_tags(self) -> list[int]:
        return list(self.acked_tags)

    def get_nacked_tags(self) -> list[int]:
        return list(self.nacked_tags)

    def get_dlq(self) -> list[RawMessage]:
        return list(self.dlq)
