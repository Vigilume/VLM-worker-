"""AioPikaReceiverGateway - production AMQP ingress for vlm.jobs (aio-pika, connect_robust)."""
from __future__ import annotations

import logging
from typing import Any, Optional

from ..config.worker_config import QueueConfig
from ..domain.models import RawMessage
from .gateway import MessageCallback, QueueReceiverGateway

log = logging.getLogger(__name__)


def delivery_count_from(headers: dict[str, Any] | None, redelivered: bool) -> int:
    """Quorum queues set ``x-delivery-count`` on redelivery; classic queues only flag ``redelivered``."""
    value = (headers or {}).get("x-delivery-count")
    if value is not None:
        try:
            return max(int(value), 0)
        except (TypeError, ValueError):
            pass
    return 1 if redelivered else 0


class AioPikaReceiverGateway(QueueReceiverGateway):
    def __init__(self, config: QueueConfig) -> None:
        self.config = config
        self.connection = None
        self.channel = None
        self.queue = None
        self.consumer_tag: Optional[str] = None
        self.inflight: dict[int, Any] = {}
        self._callback: Optional[MessageCallback] = None

    async def connect(self) -> None:
        import aio_pika

        self.connection = await aio_pika.connect_robust(self.config.rabbitmq_url)
        self.channel = await self.connection.channel(publisher_confirms=True, on_return_raises=True)
        await self.channel.set_qos(prefetch_count=self.config.prefetch_count)
        log.info("AMQP connected", extra={"prefetch": self.config.prefetch_count})

    async def verify_jobs_queue(self) -> None:
        # passive=True: never create topology; fail fast if the Backend has not declared it.
        self.queue = await self.channel.declare_queue(self.config.jobs_queue, passive=True)
        log.info("jobs queue verified", extra={"queue": self.config.jobs_queue})

    async def start_consuming(self, callback: MessageCallback) -> None:
        self._callback = callback
        self.consumer_tag = await self.queue.consume(self._on_message, no_ack=False)

    async def _on_message(self, message) -> None:
        headers = dict(message.headers or {})
        raw = RawMessage(
            body=bytes(message.body), delivery_tag=int(message.delivery_tag),
            delivery_count=delivery_count_from(headers, bool(message.redelivered)),
            message_id=message.message_id, correlation_id=message.correlation_id, headers=headers,
        )
        self.inflight[raw.delivery_tag] = message
        assert self._callback is not None
        await self._callback(raw)

    async def pause_consuming(self) -> None:
        if self.queue is not None and self.consumer_tag is not None:
            await self.queue.cancel(self.consumer_tag)
            self.consumer_tag = None

    async def resume_consuming(self) -> None:
        if self.queue is not None and self.consumer_tag is None and self._callback is not None:
            self.consumer_tag = await self.queue.consume(self._on_message, no_ack=False)

    async def ack(self, delivery_tag: int) -> None:
        message = self.inflight.pop(delivery_tag, None)
        if message is not None:
            await message.ack()

    async def nack(self, delivery_tag: int, requeue: bool = True) -> None:
        message = self.inflight.pop(delivery_tag, None)
        if message is not None:
            await message.nack(requeue=requeue)

    async def reject(self, delivery_tag: int) -> None:
        message = self.inflight.pop(delivery_tag, None)
        if message is not None:
            await message.reject(requeue=False)  # -> dead-letter exchange -> vlm.jobs.dlq

    def get_channel(self) -> Any:
        return self.channel

    async def close(self) -> None:
        try:
            await self.pause_consuming()
        except Exception:  # pragma: no cover - already closing
            pass
        if self.channel is not None and not self.channel.is_closed:
            await self.channel.close()
        if self.connection is not None and not self.connection.is_closed:
            await self.connection.close()
