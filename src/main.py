"""VLM Worker entrypoint: ``python -m src.main [--env-file .env]``.

Loads WorkerConfig once, wires VLMWorkerEngine and the Layer 1 receiver for the configured
QUEUE_MODE / RESULT_SENDER_MODE, and handles SIGINT / SIGTERM gracefully.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from typing import Optional

from .config.worker_config import WorkerConfig
from .domain.enums import QueueMode, SenderMode
from .domain.exceptions import ConfigError
from .engine.worker_engine import VLMWorkerEngine
from .logging_setup import setup_logging
from .messaging.aio_pika_gateway import AioPikaReceiverGateway
from .messaging.gateway import QueueReceiverGateway
from .messaging.local_json_gateway import LocalJsonQueueGateway
from .messaging.receiver import EventQueueReceiver, StartupError
from .sender.rabbitmq_sender import RabbitMQResultSender

log = logging.getLogger("vlm_worker")


def build_gateway(config: WorkerConfig) -> QueueReceiverGateway:
    if config.queue.queue_mode is QueueMode.LOCAL_JSON:
        return LocalJsonQueueGateway(config.queue, dlq_file=config.queue.local_dlq_file)
    return AioPikaReceiverGateway(config.queue)


def _install_signal_handlers(receiver: EventQueueReceiver) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, receiver.request_shutdown)
        except (NotImplementedError, RuntimeError, ValueError):  # Windows: no loop signal handlers
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(receiver.request_shutdown))


async def run_worker(config: WorkerConfig, engine: Optional[VLMWorkerEngine] = None,
                     gateway: Optional[QueueReceiverGateway] = None) -> int:
    gateway = gateway or build_gateway(config)
    engine = engine or VLMWorkerEngine.from_config(config, channel_provider=gateway.get_channel)
    checks = []
    if config.sender.sender_mode is SenderMode.RABBITMQ and isinstance(engine.result_sender, RabbitMQResultSender):
        checks.append(engine.result_sender.verify_results_queue)  # fail fast if vlm.results is missing
    receiver = EventQueueReceiver(config.queue, gateway, engine.handle, engine.health_check, startup_checks=checks)
    _install_signal_handlers(receiver)
    try:
        await receiver.run()
        return 0
    except (StartupError, FileNotFoundError, ValueError) as exc:
        log.error("worker failed to start: %s", exc)
        return 2
    except Exception as exc:
        log.exception("worker crashed: %s", exc)
        return 1
    finally:
        await engine.close()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Vigilume VLM Worker")
    parser.add_argument("--env-file", default=".env", help="path to the .env file (default: .env)")
    args = parser.parse_args(argv)
    try:
        config = WorkerConfig.from_env(args.env_file)
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    setup_logging(config.log_level, config.log_format)
    log.info("starting VLM worker", extra={
        "queue_mode": config.queue.queue_mode.value, "sender_mode": config.sender.sender_mode.value,
        "vision": f"{config.vision_inference.provider_type.value}:{config.vision_inference.model_name}",
        "summary": f"{config.summary_inference.provider_type.value}:{config.summary_inference.model_name}",
    })
    return asyncio.run(run_worker(config))


if __name__ == "__main__":
    sys.exit(main())
