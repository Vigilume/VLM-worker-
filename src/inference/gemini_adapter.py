"""GeminiAdapter - Google Gemini REST client (generateContent) for vision or text."""
from __future__ import annotations

import base64
import time
from typing import Any, Optional

import httpx

from ..config.worker_config import InferenceConfig
from ..domain.exceptions import InferenceConfigError, InferenceInfraError
from ..domain.models import InferenceResponse, PromptSpec
from .base import CostEstimator, InferenceClient, log_inference, raise_for_status, safe_int


class GeminiAdapter(InferenceClient):
    provider_name = "GEMINI"

    def __init__(self, config: InferenceConfig, http_client: Optional[httpx.AsyncClient] = None) -> None:
        if not config.gemini_api_key:
            raise InferenceConfigError(self.provider_name, "GEMINI_API_KEY is not set")
        self.config = config
        self.model_name = config.model_name
        self.base_url = config.gemini_base_url.rstrip("/")
        model = config.model_name
        self.model_path = model if model.startswith("models/") else f"models/{model}"
        self.cost_estimator = CostEstimator(config.input_price_per_1m_tokens, config.output_price_per_1m_tokens)
        headers = {"Content-Type": "application/json", "x-goog-api-key": config.gemini_api_key}
        timeout = httpx.Timeout(config.http_timeout_s, connect=min(10.0, config.http_timeout_s))
        self.http_client = http_client or httpx.AsyncClient(headers=headers, timeout=timeout)
        if http_client is not None:
            self.http_client.headers.update(headers)

    async def health_check(self) -> bool:
        try:
            response = await self.http_client.get(f"{self.base_url}/{self.model_path}", timeout=10.0)
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    async def generate_vision(self, frames_jpeg: list[bytes], prompt: PromptSpec) -> InferenceResponse:
        parts: list[dict[str, Any]] = [{"text": prompt.user_prompt}]
        for jpeg in frames_jpeg:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpeg).decode("ascii")}})
        return await self._generate(self.build_payload(prompt, parts), kind="vision")

    async def generate_text(self, prompt: PromptSpec) -> InferenceResponse:
        return await self._generate(self.build_payload(prompt, [{"text": prompt.user_prompt}]), kind="text")

    async def close(self) -> None:
        await self.http_client.aclose()

    def build_payload(self, prompt: PromptSpec, parts: list[dict[str, Any]]) -> dict[str, Any]:
        generation: dict[str, Any] = {"temperature": self.config.temperature}
        if self.config.max_tokens:
            generation["maxOutputTokens"] = self.config.max_tokens
        if self.config.enable_thinking:
            generation["thinkingConfig"] = {"includeThoughts": True}
        return {
            "systemInstruction": {"parts": [{"text": prompt.system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": generation,
        }

    async def _generate(self, payload: dict[str, Any], kind: str) -> InferenceResponse:
        url = f"{self.base_url}/{self.model_path}:generateContent"
        start = time.perf_counter()
        try:
            response = await self.http_client.post(url, json=payload)
        except httpx.TimeoutException as exc:
            raise InferenceInfraError(self.provider_name, f"Request timed out: {exc!r}") from exc
        except httpx.HTTPError as exc:
            raise InferenceInfraError(self.provider_name, f"Connection error: {exc!r}") from exc
        latency_ms = (time.perf_counter() - start) * 1000.0
        raise_for_status(self.provider_name, response)
        try:
            body = response.json()
        except ValueError as exc:
            raise InferenceInfraError(self.provider_name, "Non-JSON response body", response.status_code) from exc

        candidates = body.get("candidates") or []
        thinking_parts, text_parts, finish = [], [], "unknown"
        if candidates:
            cand = candidates[0] or {}
            finish = str(cand.get("finishReason") or "unknown").lower()
            for part in (cand.get("content") or {}).get("parts") or []:
                if not isinstance(part, dict) or "text" not in part:
                    continue
                (thinking_parts if part.get("thought") else text_parts).append(part["text"])
        else:
            block = (body.get("promptFeedback") or {}).get("blockReason")
            finish = f"blocked:{block}" if block else "no_candidates"
        usage = body.get("usageMetadata") or {}
        prompt_tokens = safe_int(usage.get("promptTokenCount"))
        completion_tokens = safe_int(usage.get("candidatesTokenCount")) + safe_int(usage.get("thoughtsTokenCount"))
        result = InferenceResponse(
            raw_text="".join(text_parts).strip(),
            thinking_text="\n".join(thinking_parts).strip() or None,
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            latency_ms=latency_ms, finish_reason="length" if finish == "max_tokens" else finish,
            model_name=str(body.get("modelVersion") or self.config.model_name),
            estimated_cost_usd=self.cost_estimator.calculate(prompt_tokens, completion_tokens),
        )
        log_inference(self.provider_name, kind, result)
        return result
