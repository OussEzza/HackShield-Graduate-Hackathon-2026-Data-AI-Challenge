"""Interchangeable model provider interfaces and factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

TModel = TypeVar("TModel", bound=BaseModel)


class ProviderUnavailableError(RuntimeError):
    """Raised when a configured external provider cannot be reached or lacks credentials."""


class ProviderOutputValidationError(ValueError):
    """Raised when an external provider returns malformed or schema-invalid output."""


class LLMProvider(ABC):
    """Abstract interface for optional structured text generation."""

    name: str = "abstract"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the provider is ready for inference."""

    @abstractmethod
    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        """Generate and validate a Pydantic-typed structured response."""

    @abstractmethod
    def draft_letter(self, context: dict[str, Any]) -> str:
        """Draft a French policyholder communication letter from validated decision data."""


class VisionProvider(ABC):
    """Abstract interface for optional damage-image analysis."""

    name: str = "abstract_vision"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the vision model is ready."""

    @abstractmethod
    def analyze_image(self, image_path: Path) -> dict[str, Any]:
        """Return structured zone/severity/confidence observations for an image."""
