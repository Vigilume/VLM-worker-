"""ResultSenderFactory - picks the Layer 12 backend from RESULT_SENDER_MODE."""
from __future__ import annotations

from typing import Any, Callable, Optional

from ..config.worker_config import SenderConfig
from ..domain.enums import SenderMode
from .base import ResultSender
from .local_file_sender import LocalFileResultSender
from .rabbitmq_sender import RabbitMQResultSender


class ResultSenderFactory:
    @staticmethod
    def create(config: SenderConfig, mq_channel: Any = None, rabbitmq_url: Optional[str] = None,
               channel_provider: Optional[Callable[[], Any]] = None) -> ResultSender:
        if config.sender_mode is SenderMode.LOCAL_FILE:
            return LocalFileResultSender(config)
        if config.sender_mode is SenderMode.RABBITMQ:
            provider = channel_provider or ((lambda: mq_channel) if mq_channel is not None else None)
            return RabbitMQResultSender(config, channel_provider=provider, rabbitmq_url=rabbitmq_url)
        raise ValueError(f"Unsupported RESULT_SENDER_MODE: {config.sender_mode}")
