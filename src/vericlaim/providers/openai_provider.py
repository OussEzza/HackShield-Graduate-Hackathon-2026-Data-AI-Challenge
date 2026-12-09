"""OpenAI-compatible LLM & Vision provider (supports OpenAI, Groq, and local Ollama)."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from vericlaim.logging_utils import redact_secrets
from vericlaim.providers.base import (
    LLMProvider,
    ProviderOutputValidationError,
    ProviderUnavailableError,
    VisionProvider,
)
from vericlaim.providers.local_provider import LocalDeterministicLLMProvider
from vericlaim.schemas import VisionDamageFinding

logger = logging.getLogger("vericlaim.providers.openai")

TModel = TypeVar("TModel", bound=BaseModel)

_IMAGE_MIME_MAP: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


class OpenAICompatibleProvider(LLMProvider, VisionProvider):
    """OpenAI-compatible provider enforcing Pydantic validation, retries, and safe fallbacks."""

    name = "openai_compatible"

    def __init__(
        self,
        api_key: str | None,
        model: str | None,
        base_url: str | None = None,
        timeout_seconds: float = 20.0,
        max_retries: int = 1,
        client: Any | None = None,
        provider_label: str = "openai_compatible",
    ) -> None:
        self._api_key = (api_key or "").strip() or None
        self._model = (model or "").strip() or None
        self._base_url = base_url
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._client = client
        self.name = provider_label
        self._fallback = LocalDeterministicLLMProvider()
        self.schema_retries: int = 0

    def is_available(self) -> bool:
        if self._client is not None:
            return bool(self._model)
        return bool(self._api_key and self._model)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key or not self._model:
            raise ProviderUnavailableError(
                f"Fournisseur '{self.name}' non configure (cle API ou modele manquant)."
            )
        kwargs: dict[str, Any] = {
            "api_key": self._api_key,
            "timeout": self._timeout_seconds,
        }
        if self._base_url:
            kwargs["base_url"] = self._base_url
        self._client = OpenAI(**kwargs)
        return self._client

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        return self._create_and_validate(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_model=response_model,
        )

    def _create_and_validate(
        self,
        messages: list[dict[str, Any]],
        response_model: type[TModel],
    ) -> TModel:
        client = self._get_client()
        last_error: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                completion = client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    temperature=0.0,
                    timeout=self._timeout_seconds,
                )
                raw_content = completion.choices[0].message.content
                if not raw_content or not isinstance(raw_content, str):
                    raise ProviderOutputValidationError("Reponse LLM vide ou non textuelle.")
                cleaned = raw_content.strip()
                if cleaned.startswith("```"):
                    cleaned = cleaned.strip("`")
                    if cleaned.startswith("json"):
                        cleaned = cleaned[4:].strip()
                parsed = json.loads(cleaned)
                return response_model.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError, ProviderOutputValidationError) as exc:
                last_error = exc
                if attempt < self._max_retries:
                    self.schema_retries += 1
                    logger.warning(
                        "Sortie LLM invalide (tentative %s/%s): %s",
                        attempt + 1,
                        self._max_retries + 1,
                        exc,
                    )
                    continue
                raise ProviderOutputValidationError(
                    f"Reponse LLM rejetee apres validation stricte: {exc}"
                ) from exc
            except Exception as exc:
                safe_msg = redact_secrets(str(exc))
                raise ProviderUnavailableError(
                    f"Fournisseur {self.name} indisponible ou delai depasse: {safe_msg}"
                ) from exc

        raise ProviderOutputValidationError(f"Echec validation LLM: {last_error}")

    def analyze_image(self, image_path: Path) -> dict[str, Any]:
        """Analyze raster damage image using OpenAI-compatible vision chat format."""
        mime = _IMAGE_MIME_MAP.get(image_path.suffix.lower())
        if not mime:
            raise ValueError(f"Format image non supporte: {image_path.suffix}")
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        finding = self._create_and_validate(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Tu es un expert sinistre auto. Retourne uniquement un JSON : "
                        '{"zone": str, "zone_code": "front"|"rear"|"left_side"|"unspecified", '
                        '"damage_types": [str], "severity": "none"|"minor"|"moderate"|"major", '
                        '"confidence": float, "description": str}.'
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Analyse les dommages sur ce vehicule."},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                },
            ],
            response_model=VisionDamageFinding,
        )
        return {
            "zone": finding.zone,
            "zone_code": finding.zone_code,
            "damage_types": finding.damage_types,
            "severity": finding.severity,
            "confidence": finding.confidence,
            "description": finding.description,
            "capability_note": f"Analyse visuelle par {self.name} ({self._model}).",
        }

    def draft_letter(self, context: dict[str, Any]) -> str:
        if not self.is_available():
            return self._fallback.draft_letter(context)

        class _LetterPayload(BaseModel):
            letter: str

        try:
            result = self.generate_structured(
                system_prompt=(
                    "Tu es un redacteur assurance automobile. Retourne uniquement un JSON "
                    '{"letter": "..."} en francais professionnel, sans accuser le client de fraude '
                    "et en conservant exactement les montants et citations fournis."
                ),
                user_prompt=json.dumps(context, ensure_ascii=False),
                response_model=_LetterPayload,
            )
            return result.letter
        except (ProviderUnavailableError, ProviderOutputValidationError) as exc:
            logger.warning("Repli deterministe pour la redaction de lettre: %s", exc)
            return self._fallback.draft_letter(context)
