"""Layer 6 - Inference Client Factory (vLLM + Gemini) with CostEstimator."""
from .base import CostEstimator, InferenceClient, split_thinking
from .factory import InferenceClientFactory
from .gemini_adapter import GeminiAdapter
from .vllm_adapter import VLLMHttpAdapter, normalize_base_url

__all__ = [
    "CostEstimator",
    "GeminiAdapter",
    "InferenceClient",
    "InferenceClientFactory",
    "VLLMHttpAdapter",
    "normalize_base_url",
    "split_thinking",
]
