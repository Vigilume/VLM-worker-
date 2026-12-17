"""Layer 1 - EventQueueReceiver: GPU gate, sequential dispatch, dispositions, pause/resume, shutdown."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Awaitable, Callable, Sequence

from ..config.worker_config import QueueConfig
from ..domain.enums import EngineDisposition
from ..domain.models import RawMessage
from .gateway import QueueReceiverGateway

log = logging.getLogger(__name__)

JobHandler = Callable[[RawMessage], Awaitable[EngineDisposition]]
HealthCheckFn = Callable[[], Awaitable[bool]]


class StartupError(RuntimeError):
    """The worker cannot start consuming (GPU never healthy, queue missing, ...)."""


class EventQueueReceiver:
    def __init__(self, config: QueueConfig, gateway: QueueReceiverGateway, engine_handler: JobHandler,
                 health_check: HealthCheckFn,
                 startup_checks: Sequence[Callable[[], Awaitable[None]]] = ()) -> None:
        self.config = config
        self.gateway = gateway
        self.engine_handler = engine_handler
        self.health_check = health_check
        self.startup_checks = list(startup_checks)  # e.g. passive check of vlm.results
        self.shutdown_event = asyncio.Event()
        self._job_lock = asyncio.Lock()
        self.processed = 0

    # ------------------------------------------------------------------ lifecycle
    async def run(self) -> None:
        try:
            healthy = await self.wait_until_gpu_healthy(timeout_s=self.config.startup_health_timeout_s or None)
            if not healthy:
                if self.shutdown_event.is_set():
                    return
                raise StartupError("Inference provider never became healthy (STARTUP_HEALTH_TIMEOUT_S reached)")
            await self.gateway.connect()
            await self.gateway.verify_jobs_queue()
            for check in self.startup_checks:
                await check()
            await self.gateway.start_consuming(self.on_raw_message)
            log.info("consuming started", extra={"queue": self.config.jobs_queue})
            waiters = [asyncio.create_task(self.shutdown_event.wait())]
            drained = getattr(self.gateway, "drained", None)
            if drained is not None and self.config.local_exit_when_done:
                waiters.append(asyncio.create_task(drained.wait()))
            done, pending = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            await self._drain()
        finally:
            await self.gateway.close()
            log.info("receiver stopped", extra={"processed": self.processed})

    def request_shutdown(self) -> None:
        if not self.shutdown_event.is_set():
            log.info("shutdown requested")
        self.shutdown_event.set()

    async def _drain(self) -> None:
        """Stop taking new jobs and let the in-flight job finish (and get its disposition)."""
        try:
            await self.gateway.pause_consuming()
        except Exception:  # pragma: no cover - transport already gone
            log.warning("pause during drain failed", exc_info=True)
        async with self._job_lock:
            pass

    # ------------------------------------------------------------------ per message
    async def on_raw_message(self, msg: RawMessage) -> None:
        async with self._job_lock:  # strictly one job at a time (prefetch=1 semantics)
            if self.shutdown_event.is_set():
                await self.gateway.nack(msg.delivery_tag, requeue=True)  # not started: give it back
                return
            try:
                disposition = await self.engine_handler(msg)
            except Exception:
                log.exception("engine raised unexpectedly; requeueing", extra={"delivery_tag": msg.delivery_tag})
                disposition = EngineDisposition.NACK_REQUEUE
            self.processed += 1
            await self.apply_disposition(msg, disposition)

    async def apply_disposition(self, msg: RawMessage, disposition: EngineDisposition) -> None:
        log.info("applying disposition", extra={"delivery_tag": msg.delivery_tag, "disposition": disposition.value,
                                                "delivery_count": msg.delivery_count})
        if disposition is EngineDisposition.ACK:
            await self.gateway.ack(msg.delivery_tag)
        elif disposition is EngineDisposition.REJECT_DLQ:
            await self.gateway.reject(msg.delivery_tag)
        elif disposition is EngineDisposition.NACK_REQUEUE:
            await self.gateway.nack(msg.delivery_tag, requeue=True)
        elif disposition is EngineDisposition.PAUSE_AND_NACK:
            await self.gateway.pause_consuming()  # pause BEFORE nack, so the job is not redelivered instantly
            await self.gateway.nack(msg.delivery_tag, requeue=True)
            healthy = await self.wait_until_gpu_healthy()
            if healthy and not self.shutdown_event.is_set():
                await self.gateway.resume_consuming()
        else:  # pragma: no cover - exhaustive enum
            raise ValueError(f"Unknown disposition {disposition}")

    async def wait_until_gpu_healthy(self, timeout_s: float | None = None) -> bool:
        """Poll health_check() until True. Returns False on shutdown or timeout."""
        deadline = None if not timeout_s else time.monotonic() + timeout_s
        attempt = 0
        while not self.shutdown_event.is_set():
            attempt += 1
            try:
                if await self.health_check():
                    if attempt > 1:
                        log.info("inference provider healthy again", extra={"attempts": attempt})
                    return True
            except Exception:
                log.warning("health check raised", exc_info=True)
            if attempt == 1 or attempt % 12 == 0:
                log.warning("inference provider not healthy; waiting",
                            extra={"attempt": attempt, "interval_s": self.config.health_poll_interval_s})
            if deadline is not None and time.monotonic() >= deadline:
                return False
            try:
                await asyncio.wait_for(self.shutdown_event.wait(), timeout=self.config.health_poll_interval_s)
            except asyncio.TimeoutError:
                pass
        return False
