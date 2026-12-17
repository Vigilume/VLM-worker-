"""MockInferenceClient - GPU-free, deterministic InferenceClient double."""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

from src.config.worker_config import InferenceConfig
from src.domain.models import InferenceResponse, PromptSpec
from src.inference.base import CostEstimator, InferenceClient

Script = Union[Sequence[Union[str, BaseException]], Callable[[int, PromptSpec], Union[str, BaseException]]]


class MockInferenceClient(InferenceClient):
    """Returns scripted texts (or raises scripted exceptions) and records every call.

    ``vision_script`` / ``text_script``: a list consumed in call order (last item repeats),
    or a callable ``(call_index, prompt) -> str | Exception``.
    """

    def __init__(self, config: Optional[InferenceConfig] = None, *, vision_script: Optional[Script] = None,
                 text_script: Optional[Script] = None, prompt_tokens: int = 1000, completion_tokens: int = 50,
                 thinking_text: Optional[str] = None, healthy: Union[bool, Sequence[bool]] = True,
                 provider_name: str = "MOCK", model_name: str = "mock-model") -> None:
        self.config = config or InferenceConfig(model_name=model_name)
        self.provider_name = provider_name
        self.model_name = self.config.model_name
        self.cost_estimator = CostEstimator(self.config.input_price_per_1m_tokens, self.config.output_price_per_1m_tokens)
        self.vision_script = vision_script if vision_script is not None else (lambda i, p: f"Scene description {i}.")
        self.text_script = text_script if text_script is not None else (lambda i, p: f"Group summary {i}.")
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.thinking_text = thinking_text
        self._health = list(healthy) if isinstance(healthy, (list, tuple)) else None
        self._healthy_const = healthy if isinstance(healthy, bool) else True
        self.vision_calls: list[tuple[int, PromptSpec]] = []  # (frame_count, prompt)
        self.text_calls: list[PromptSpec] = []
        self.health_calls = 0
        self.closed = False

    async def health_check(self) -> bool:
        self.health_calls += 1
        if self._health is not None:
            return self._health.pop(0) if len(self._health) > 1 else self._health[0]
        return self._healthy_const

    @staticmethod
    def _next(script: Script, index: int, prompt: PromptSpec):
        if callable(script):
            return script(index, prompt)
        return script[min(index, len(script) - 1)]

    def _respond(self, value) -> InferenceResponse:
        if isinstance(value, BaseException):
            raise value
        return InferenceResponse(
            raw_text=value, thinking_text=self.thinking_text, prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens, latency_ms=12.5, finish_reason="stop",
            model_name=self.model_name,
            estimated_cost_usd=self.cost_estimator.calculate(self.prompt_tokens, self.completion_tokens),
        )

    async def generate_vision(self, frames_jpeg: list[bytes], prompt: PromptSpec) -> InferenceResponse:
        index = len(self.vision_calls)
        self.vision_calls.append((len(frames_jpeg), prompt))
        return self._respond(self._next(self.vision_script, index, prompt))

    async def generate_text(self, prompt: PromptSpec) -> InferenceResponse:
        index = len(self.text_calls)
        self.text_calls.append(prompt)
        return self._respond(self._next(self.text_script, index, prompt))

    async def close(self) -> None:
        self.closed = True
