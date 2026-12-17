"""RabbitMQResultSender - persistent publish to vlm.results with publisher confirms."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Optional

from ..config.worker_config import SenderConfig
from ..domain.enums import ResponseSignal, ResponseType
from ..domain.models import SendReceipt, VLMOutput
from .base import ResultSender, serialize_output

log = logging.getLogger(__name__)


class RabbitMQResultSender(ResultSender):
    """Publishes via the default exchange to ``VLM_RESULTS_QUEUE``.

    The channel is taken from ``channel_provider`` (normally Layer 1's channel, so one TCP
    connection is shared). If none is given, the sender opens its own robust connection
    on first use. The channel must have publisher confirms enabled (aio-pika default).
    """

    def __init__(self, config: SenderConfig, channel_provider: Optional[Callable[[], Any]] = None,
                 rabbitmq_url: Optional[str] = None) -> None:
        self.config = config
        self.channel_provider = channel_provider
        self.rabbitmq_url = rabbitmq_url
        self._own_connection = None
        self._own_channel = None

    async def _get_channel(self):
        if self.channel_provider is not None:
            channel = self.channel_provider()
            if channel is not None:
                return channel
        if self._own_channel is None or self._own_channel.is_closed:
            import aio_pika

            if not self.rabbitmq_url:
                raise RuntimeError("No AMQP channel available and no RABBITMQ_URL to connect with")
            self._own_connection = await aio_pika.connect_robust(self.rabbitmq_url)
            self._own_channel = await self._own_connection.channel(publisher_confirms=True, on_return_raises=True)
        return self._own_channel

    async def verify_results_queue(self) -> None:
        """Fail fast at startup if vlm.results does not exist (passive declare)."""
        channel = await self._get_channel()
        await channel.declare_queue(self.config.results_queue, passive=True)

    async def send(self, output: VLMOutput, response_type: ResponseType, correlation_id: Optional[str] = None) -> SendReceipt:
        destination = self.config.results_queue
        try:
            body = serialize_output(output, response_type)
        except (ValueError, TypeError) as exc:
            log.error("result serialization failed", extra={"event_id": output.event_id, "error": str(exc)})
            return SendReceipt(output.event_id, response_type, ResponseSignal.SERIALIZATION_FAILED, 0, destination, str(exc))
        try:
            import aio_pika

            channel = await self._get_channel()
            message = aio_pika.Message(
                body=body,
                content_type="application/json",
                content_encoding="utf-8",
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                correlation_id=correlation_id,
                message_id=output.event_id,
                headers={"response_type": response_type.value, "event_id": output.event_id},
            )
            await asyncio.wait_for(
                channel.default_exchange.publish(message, routing_key=destination, mandatory=True),
                timeout=self.config.publish_timeout_s,
            )
        except Exception as exc:  # broker down, confirm NACK, unroutable, timeout ...
            log.error("result publish failed", extra={"event_id": output.event_id, "error": repr(exc)})
            return SendReceipt(output.event_id, response_type, ResponseSignal.PUBLISH_FAILED_RETRY, len(body),
                               destination, repr(exc))
        log.info("result published", extra={"event_id": output.event_id, "response_type": response_type.value,
                                            "queue": destination, "bytes": len(body)})
        return SendReceipt(output.event_id, response_type, ResponseSignal.PUBLISHED_ACK, len(body), destination)

    async def close(self) -> None:
        if self._own_connection is not None:
            await self._own_connection.close()
            self._own_connection = None
            self._own_channel = None
