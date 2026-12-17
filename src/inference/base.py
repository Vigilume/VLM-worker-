"""Layer 6 - InferenceClient interface, CostEstimator and shared helpers."""
from __future__ import annotations

import abc
import logging
import re
from typing import Any, Optional

import httpx

from ..domain.exceptions import InferenceConfigError, InferenceInfraError
from ..domain.models import InferenceResponse, PromptSpec

log = logging.getLogger(__name__)


class CostEstimator:
    """cost = prompt_tokens / 1M * input_price + completion_tokens / 1M * output_price."""

    def __init__(self, input_price_per_1m: float = 0.0, output_price_per_1m: float = 0.0) -> None:
        self.input_price_per_1m = float(input_price_per_1m)
        self.output_price_per_1m = float(output_price_per_1m)

    def calculate(self, prompt_tokens: int, completion_tokens: int) -> float:
        cost = (max(prompt_tokens, 0) / 1_000_000) * self.input_price_per_1m + \
               (max(completion_tokens, 0) / 1_000_000) * self.output_price_per_1m
        return round(cost, 10)


class InferenceClient(abc.ABC):
    """Provider-agnostic client used by Layer 8 (vision) and Layer 10 (text)."""

    provider_name: str = "UNKNOWN"
    model_name: str = ""

    @abc.abstractmethod
    async def health_check(self) -> bool:
        """True when the provider is ready to serve requests."""

    @abc.abstractmethod
    async def generate_vision(self, frames_jpeg: list[bytes], prompt: PromptSpec) -> InferenceResponse:
        """Pass 1: multimodal request (JPEG frames + prompt)."""

    @abc.abstractmethod
    async def generate_text(self, prompt: PromptSpec) -> InferenceResponse:
        """Pass 2: text-only request."""

    async def close(self) -> None:  # pragma: no cover - default no-op
        return None


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def split_thinking(content: str, reasoning: Optional[str] = None) -> tuple[Optional[str], str]:
    """Separate a reasoning trace from the answer.

    Handles vLLM's ``reasoning``/``reasoning_content`` field (reasoning parser enabled) and
    inline ``<think>...</think>`` blocks (no parser), including a missing opening tag.
    """
    thinking_parts: list[str] = []
    if reasoning and reasoning.strip():
        thinking_parts.append(reasoning.strip())
    text = content or ""
    for match in _THINK_RE.findall(text):
        if match.strip():
            thinking_parts.append(match.strip())
    text = _THINK_RE.sub("", text)
    if "</think>" in text.lower():  # opening tag was consumed by the chat template
        idx = text.lower().rfind("</think>")
        head, text = text[:idx], text[idx + len("</think>"):]
        if head.strip():
            thinking_parts.append(head.strip())
    thinking = "\n".join(thinking_parts) if thinking_parts else None
    return thinking, text.strip()


def raise_for_status(provider: str, response: httpx.Response) -> None:
    """Two-bucket error translation: 429/5xx -> transient, other 4xx -> permanent config error."""
    status = response.status_code
    if status < 400:
        return
    try:
        detail = response.text[:500]
    except Exception:  # pragma: no cover - streaming edge case
        detail = ""
    if status == 429 or status >= 500:
        raise InferenceInfraError(provider, f"Server returned HTTP {status}: {detail}", status)
    raise InferenceConfigError(provider, f"Request rejected with HTTP {status}: {detail}", status)


def safe_int(value: Any) -> int:
    try:
        return max(int(value or 0), 0)
    except (TypeError, ValueError):
        return 0


def log_inference(provider: str, kind: str, resp: InferenceResponse) -> None:
    log.info(
        "inference call",
        extra={
            "provider": provider, "kind": kind, "model": resp.model_name,
            "prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens,
            "latency_ms": round(resp.latency_ms, 1), "finish_reason": resp.finish_reason,
            "estimated_cost_usd": resp.estimated_cost_usd,
        },
    )
    if resp.finish_reason == "length":
        log.warning("model output truncated (finish_reason=length); consider raising MAX_TOKENS",
                    extra={"provider": provider, "model": resp.model_name})
