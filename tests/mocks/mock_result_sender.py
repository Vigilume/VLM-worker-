"""MockResultSender - captures serialized payloads in memory, with scripted delivery signals."""
from __future__ import annotations

import json
from typing import Optional, Sequence

from src.domain.enums import ResponseSignal, ResponseType
from src.domain.models import SendReceipt, VLMOutput
from src.sender.base import ResultSender, serialize_output


class MockResultSender(ResultSender):
    def __init__(self, signals: Optional[Sequence[ResponseSignal]] = None) -> None:
        self.signals = list(signals or [])
        self.receipts: list[SendReceipt] = []
        self.sent_payloads: list[bytes] = []
        self.outputs: list[VLMOutput] = []
        self.response_types: list[ResponseType] = []
        self.correlation_ids: list[Optional[str]] = []
        self.closed = False

    async def send(self, output: VLMOutput, response_type: ResponseType, correlation_id: Optional[str] = None) -> SendReceipt:
        signal = self.signals.pop(0) if self.signals else ResponseSignal.PUBLISHED_ACK
        payload = b""
        if signal is not ResponseSignal.SERIALIZATION_FAILED:
            payload = serialize_output(output, response_type)
        receipt = SendReceipt(output.event_id, response_type, signal, len(payload), "mock://vlm.results",
                              None if signal is ResponseSignal.PUBLISHED_ACK else "scripted failure")
        self.receipts.append(receipt)
        self.outputs.append(output)
        self.response_types.append(response_type)
        self.correlation_ids.append(correlation_id)
        if signal is ResponseSignal.PUBLISHED_ACK:
            self.sent_payloads.append(payload)
        return receipt

    def last_json(self) -> dict:
        return json.loads(self.sent_payloads[-1])

    async def close(self) -> None:
        self.closed = True
