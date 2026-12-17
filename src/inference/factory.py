"""InferenceClientFactory - builds the Pass 1 (vision) and Pass 2 (summary) clients once at startup."""
from __future__ import annotations

from ..config.worker_config import InferenceConfig
from ..domain.enums import ProviderType
from ..domain.exceptions import InferenceConfigError
from .base import InferenceClient
from .gemini_adapter import GeminiAdapter
from .vllm_adapter import VLLMHttpAdapter


class InferenceClientFactory:
    @staticmethod
    def create(config: InferenceConfig) -> InferenceClient:
        if config.provider_type is ProviderType.VLLM:
            return VLLMHttpAdapter(config)
        if config.provider_type is ProviderType.GEMINI:
            return GeminiAdapter(config)
        raise InferenceConfigError(str(config.provider_type), "Unsupported provider type")

    @classmethod
    def create_pair(cls, vision_cfg: InferenceConfig, summary_cfg: InferenceConfig) -> tuple[InferenceClient, InferenceClient]:
        """Reuse one client when both passes target the identical provider/model/pricing."""
        vision = cls.create(vision_cfg)
        if summary_cfg == vision_cfg:
            return vision, vision
        return vision, cls.create(summary_cfg)
