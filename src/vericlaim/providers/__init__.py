"""Provider exports and factory for Gemini, Groq, Ollama, OpenAI, YOLOv8 ONNX, and Local."""

from __future__ import annotations

from vericlaim.config import Settings
from vericlaim.providers.base import (
    LLMProvider,
    ProviderOutputValidationError,
    ProviderUnavailableError,
    VisionProvider,
)
from vericlaim.providers.gemini_provider import GeminiMultimodalProvider
from vericlaim.providers.local_provider import (
    LocalDeterministicLLMProvider,
    LocalOpenCVVisionProvider,
)
from vericlaim.providers.openai_provider import OpenAICompatibleProvider
from vericlaim.providers.yolo_onnx_provider import (
    YOLOv8VehiDEVisionProvider,
    render_annotated_image,
)


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate configured LLM provider with safe deterministic default."""
    if settings.llm_provider == "gemini":
        return GeminiMultimodalProvider(
            api_key=settings.gemini_api_key or settings.llm_api_key,
            model=settings.llm_model or settings.gemini_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if settings.llm_provider == "groq":
        return OpenAICompatibleProvider(
            api_key=settings.groq_api_key or settings.llm_api_key,
            model=settings.llm_model or settings.groq_model,
            base_url=settings.llm_base_url or "https://api.groq.com/openai/v1",
            timeout_seconds=settings.llm_timeout_seconds,
            provider_label="groq",
        )
    if settings.llm_provider == "ollama":
        return OpenAICompatibleProvider(
            api_key=settings.llm_api_key or "ollama",
            model=settings.llm_model or settings.ollama_model,
            base_url=settings.llm_base_url or settings.ollama_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            provider_label="ollama",
        )
    if settings.llm_provider == "openai":
        return OpenAICompatibleProvider(
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            provider_label="openai_compatible",
        )
    return LocalDeterministicLLMProvider()


def build_vision_provider(
    settings: Settings | None = None,
    llm_provider: LLMProvider | None = None,
) -> VisionProvider:
    """Select the strongest available Vision provider without ever fabricating detections.

    Priority:
    1. Local CPU YOLOv8 ONNX weights trained on VehiDE (if models/vehide_yolov8.onnx exists)
    2. Configured Gemini Multimodal Vision (if active)
    3. Configured OpenAI-compatible Vision model (only for explicit vision models)
    4. Local OpenCV heuristic quality/saliency analyzer
    """
    if settings is not None:
        yolo = YOLOv8VehiDEVisionProvider(
            model_path=settings.yolo_model_path,
            conf_threshold=settings.yolo_conf_threshold,
            iou_threshold=settings.yolo_iou_threshold,
        )
        if yolo.is_available():
            return yolo

    if isinstance(llm_provider, GeminiMultimodalProvider) and llm_provider.is_available():
        return llm_provider

    if (
        isinstance(llm_provider, OpenAICompatibleProvider)
        and llm_provider.is_available()
        and settings is not None
        and settings.llm_provider in {"openai", "ollama", "groq"}
    ):
        model_name = (settings.llm_model or "").lower()
        if any(tag in model_name for tag in ("4o", "vision", "llava", "scout", "maverick", "vl")):
            return llm_provider

    return LocalOpenCVVisionProvider()


__all__ = [
    "GeminiMultimodalProvider",
    "LLMProvider",
    "LocalDeterministicLLMProvider",
    "LocalOpenCVVisionProvider",
    "OpenAICompatibleProvider",
    "ProviderOutputValidationError",
    "ProviderUnavailableError",
    "VisionProvider",
    "YOLOv8VehiDEVisionProvider",
    "build_llm_provider",
    "build_vision_provider",
    "render_annotated_image",
]
