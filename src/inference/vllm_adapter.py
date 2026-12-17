"""VLLMHttpAdapter - OpenAI-compatible client for the separated vLLM GPU server (Layer 7)."""
from __future__ import annotations

import base64
import time
from typing import Any, Optional

import httpx

from ..config.worker_config import InferenceConfig
from ..domain.exceptions import InferenceInfraError
from ..domain.models import InferenceResponse, PromptSpec
from .base import CostEstimator, InferenceClient, log_inference, raise_for_status, safe_int, split_thinking


def normalize_base_url(url: str) -> str:
    """Accept ``http://host:8000``, ``http://host:8000/`` or ``http://host:8000/v1``."""
    url = (url or "").strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[: -len("/v1")]
    return url


class VLLMHttpAdapter(InferenceClient):
    provider_name = "VLLM"

    def __init__(self, config: InferenceConfig, http_client: Optional[httpx.AsyncClient] = None) -> None:
        self.config = config
        self.model_name = config.model_name
        self.base_url = normalize_base_url(config.vllm_base_url)
        self.cost_estimator = CostEstimator(config.input_price_per_1m_tokens, config.output_price_per_1m_tokens)
        headers = {"Content-Type": "application/json"}
        if config.vllm_api_key and config.vllm_api_key.upper() != "EMPTY":
            headers["Authorization"] = f"Bearer {config.vllm_api_key}"
        timeout = httpx.Timeout(config.http_timeout_s, connect=min(10.0, config.http_timeout_s))
        self.http_client = http_client or httpx.AsyncClient(
            base_url=self.base_url, headers=headers, timeout=timeout,
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
        )
        if http_client is not None:
            self.http_client.headers.update(headers)

    # ------------------------------------------------------------------ interface
    async def health_check(self) -> bool:
        try:
            response = await self.http_client.get(f"{self.base_url}/health", timeout=10.0)
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    async def generate_vision(self, frames_jpeg: list[bytes], prompt: PromptSpec) -> InferenceResponse:
        return await self._complete(self.build_vision_payload(frames_jpeg, prompt), kind="vision")

    async def generate_text(self, prompt: PromptSpec) -> InferenceResponse:
        return await self._complete(self.build_text_payload(prompt), kind="text")

    async def close(self) -> None:
        await self.http_client.aclose()

    # ------------------------------------------------------------------ payloads
    def _base_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": self.config.temperature,
            "chat_template_kwargs": {"enable_thinking": bool(self.config.enable_thinking)},
        }
        if self.config.max_tokens:
            payload["max_tokens"] = self.config.max_tokens
        return payload

    def build_vision_payload(self, frames_jpeg: list[bytes], prompt: PromptSpec) -> dict[str, Any]:
        # Text before images keeps the (identical per job) user text inside the cacheable prefix.
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt.user_prompt}]
        for jpeg in frames_jpeg:
            data_uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": data_uri}})
        return self._base_payload([
            {"role": "system", "content": prompt.system_prompt},
            {"role": "user", "content": content},
        ])

    def build_text_payload(self, prompt: PromptSpec) -> dict[str, Any]:
        return self._base_payload([
            {"role": "system", "content": prompt.system_prompt},
            {"role": "user", "content": prompt.user_prompt},
        ])

    # ------------------------------------------------------------------ call
    async def _complete(self, payload: dict[str, Any], kind: str) -> InferenceResponse:
        start = time.perf_counter()
        try:
            response = await self.http_client.post(f"{self.base_url}/v1/chat/completions", json=payload)
        except httpx.TimeoutException as exc:
            raise InferenceInfraError(self.provider_name, f"Request timed out after {self.config.http_timeout_s}s: {exc!r}") from exc
        except httpx.HTTPError as exc:
            raise InferenceInfraError(self.provider_name, f"Connection error: {exc!r}") from exc
        latency_ms = (time.perf_counter() - start) * 1000.0
        raise_for_status(self.provider_name, response)
        try:
            body = response.json()
        except ValueError as exc:
            raise InferenceInfraError(self.provider_name, "Server returned a non-JSON body", response.status_code) from exc
        thinking, text, finish = self.extract_thinking_and_text(body)
        usage = body.get("usage") or {}
        prompt_tokens = safe_int(usage.get("prompt_tokens"))
        completion_tokens = safe_int(usage.get("completion_tokens"))
        result = InferenceResponse(
            raw_text=text, thinking_text=thinking,
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            latency_ms=latency_ms, finish_reason=finish,
            model_name=str(body.get("model") or self.config.model_name),
            estimated_cost_usd=self.cost_estimator.calculate(prompt_tokens, completion_tokens),
        )
        log_inference(self.provider_name, kind, result)
        return result

    def extract_thinking_and_text(self, body: dict[str, Any]) -> tuple[Optional[str], str, str]:
        choices = body.get("choices") or []
        if not choices:
            raise InferenceInfraError(self.provider_name, "Response contains no choices")
        choice = choices[0] or {}
        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, list):  # some servers return content parts
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        thinking, text = split_thinking(content or "", reasoning)
        return thinking, text, str(choice.get("finish_reason") or "unknown")
