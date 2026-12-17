"""Layer 1 - QueueReceiverGateway interface and the in-memory base used by local dev and tests."""
from __future__ import annotations

import abc
import asyncio
import logging
from collections import deque
from typing import Any, Awaitable, Callable, Optional

from ..domain.models import RawMessage

log = logging.getLogger(__name__)

MessageCallback = Callable[[RawMessage], Awaitable[None]]


class QueueReceiverGateway(abc.ABC):
    """Transport behind EventQueueReceiver (aio-pika in prod, in-memory locally / in tests)."""

    #: Set by gateways that can run out of work (local JSON); EventQueueReceiver exits when set.
    drained: Optional[asyncio.Event] = None

    @abc.abstractmethod
    async def connect(self) -> None: ...

    @abc.abstractmethod
    async def verify_jobs_queue(self) -> None: ...

    @abc.abstractmethod
    async def start_consuming(self, callback: MessageCallback) -> None: ...

    @abc.abstractmethod
    async def pause_consuming(self) -> None: ...

    @abc.abstractmethod
    async def resume_consuming(self) -> None: ...

    @abc.abstractmethod
    async def ack(self, delivery_tag: int) -> None: ...

    @abc.abstractmethod
    async def nack(self, delivery_tag: int, requeue: bool = True) -> None: ...

    @abc.abstractmethod
    async def reject(self, delivery_tag: int) -> None: ...

    def get_channel(self) -> Any:
        return None

    @abc.abstractmethod
    async def close(self) -> None: ...


class InMemoryQueueGateway(QueueReceiverGateway):
    """Sequential in-memory broker (prefetch=1 semantics, quorum-queue style redelivery counting)."""

    def __init__(self) -> None:
        self.inbox: deque[RawMessage] = deque()
        self.inflight: dict[int, RawMessage] = {}
        self.acked_tags: list[int] = []
        self.nacked_tags: list[int] = []
        self.rejected_tags: list[int] = []
        self.dlq: list[RawMessage] = []
        self.events: list[tuple[str, int]] = []  # ordered log of gateway calls, handy for assertions
        self.paused = False
        self.closed = False
        self.drained = asyncio.Event()
        self._wake = asyncio.Event()
        self._next_tag = 1
        self._callback: Optional[MessageCallback] = None
        self._task: Optional[asyncio.Task] = None

    # ------------------------------------------------------------------ helpers
    def push(self, body: bytes | str, message_id: Optional[str] = None, correlation_id: Optional[str] = None,
             delivery_count: int = 0) -> int:
        if isinstance(body, str):
            body = body.encode("utf-8")
        tag = self._next_tag
        self._next_tag += 1
        self.inbox.append(RawMessage(body=body, delivery_tag=tag, delivery_count=delivery_count,
                                     message_id=message_id, correlation_id=correlation_id,
                                     headers={"x-delivery-count": delivery_count}))
        self.drained.clear()
        self._wake.set()
        return tag

    # ------------------------------------------------------------------ interface
    async def connect(self) -> None:
        return None

    async def verify_jobs_queue(self) -> None:
        return None

    async def start_consuming(self, callback: MessageCallback) -> None:
        self._callback = callback
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._pump(), name="in-memory-queue-pump")

    async def pause_consuming(self) -> None:
        self.paused = True
        self.events.append(("pause", 0))

    async def resume_consuming(self) -> None:
        self.paused = False
        self.events.append(("resume", 0))
        self._wake.set()

    async def ack(self, delivery_tag: int) -> None:
        self.inflight.pop(delivery_tag, None)
        self.acked_tags.append(delivery_tag)
        self.events.append(("ack", delivery_tag))

    async def nack(self, delivery_tag: int, requeue: bool = True) -> None:
        msg = self.inflight.pop(delivery_tag, None)
        self.nacked_tags.append(delivery_tag)
        self.events.append(("nack", delivery_tag))
        if msg is not None and requeue:
            tag = self._next_tag
            self._next_tag += 1
            count = msg.delivery_count + 1
            self.inbox.appendleft(RawMessage(body=msg.body, delivery_tag=tag, delivery_count=count,
                                             message_id=msg.message_id, correlation_id=msg.correlation_id,
                                             headers={**msg.headers, "x-delivery-count": count}))
            self.drained.clear()
            self._wake.set()
        elif msg is not None:
            self.dlq.append(msg)

    async def reject(self, delivery_tag: int) -> None:
        msg = self.inflight.pop(delivery_tag, None)
        self.rejected_tags.append(delivery_tag)
        self.events.append(("reject", delivery_tag))
        if msg is not None:
            self.dlq.append(msg)
            self._on_dead_letter(msg)

    def _on_dead_letter(self, msg: RawMessage) -> None:  # hook for subclasses
        return None

    async def close(self) -> None:
        self.closed = True
        self._wake.set()
        if self._task is not None and not self._task.done() and self._task is not asyncio.current_task():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass

    # ------------------------------------------------------------------ delivery loop
    async def _pump(self) -> None:
        while not self.closed:
            if self.paused or self.inflight or not self.inbox:
                if not self.inbox and not self.inflight and not self.paused:
                    self.drained.set()
                self._wake.clear()
                await self._wake.wait()
                continue
            msg = self.inbox.popleft()
            self.inflight[msg.delivery_tag] = msg
            try:
                assert self._callback is not None
                await self._callback(msg)
            except asyncio.CancelledError:
                raise
            except Exception:  # the receiver should never raise; keep the pump alive
                log.exception("message callback raised", extra={"delivery_tag": msg.delivery_tag})
                if msg.delivery_tag in self.inflight:
                    await self.nack(msg.delivery_tag, requeue=False)
