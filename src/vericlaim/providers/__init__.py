"""Provider exports and factory."""

from __future__ import annotations

from vericlaim.config import Settings
from vericlaim.providers.base import (
    LLMProvider,
    ProviderOutputValidationError,
    ProviderUnavailableError,
    VisionProvider,
)
from vericlaim.providers.local_provider import (
    LocalDeterministicLLMProvider,
    LocalOpenCVVisionProvider,
)
from vericlaim.providers.openai_provider import OpenAICompatibleProvider


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate configured LLM provider with safe deterministic default."""
    if settings.llm_provider == "openai":
        return OpenAICompatibleProvider(
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    return LocalDeterministicLLMProvider()


def build_vision_provider() -> VisionProvider:
    """Instantiate local OpenCV raster analyzer."""
    return LocalOpenCVVisionProvider()


__all__ = [
    "LLMProvider",
    "LocalDeterministicLLMProvider",
    "LocalOpenCVVisionProvider",
    "OpenAICompatibleProvider",
    "ProviderOutputValidationError",
    "ProviderUnavailableError",
    "VisionProvider",
    "build_llm_provider",
    "build_vision_provider",
]
