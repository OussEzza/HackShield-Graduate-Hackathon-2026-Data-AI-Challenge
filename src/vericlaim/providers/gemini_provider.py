"""Gemini multimodal provider (Vision + PDF Document AI + structured JSON + French letters)."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from vericlaim.logging_utils import redact_secrets
from vericlaim.providers.base import (
    LLMProvider,
    ProviderOutputValidationError,
    ProviderUnavailableError,
    VisionProvider,
)
from vericlaim.providers.local_provider import LocalDeterministicLLMProvider
from vericlaim.schemas import DocumentEstimateFinding, VisionDamageFinding

logger = logging.getLogger("vericlaim.providers.gemini")

TModel = TypeVar("TModel", bound=BaseModel)

_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

_MIME_MAP: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".pdf": "application/pdf",
    ".txt": "text/plain",
}


class GeminiMultimodalProvider(LLMProvider, VisionProvider):
    """Gemini REST multimodal provider supporting image damage analysis and PDF extraction."""

    name = "gemini_multimodal"

    def __init__(
        self,
        api_key: str | None,
        model: str = "gemini-3.5-flash-lite",
        timeout_seconds: float = 20.0,
        max_retries: int = 1,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip() or None
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._http_client = http_client
        self._fallback = LocalDeterministicLLMProvider()
        self.schema_retries: int = 0
        self.last_token_count: int = 0

    def is_available(self) -> bool:
        return bool(self._api_key and self._model)

    def _endpoint_url(self) -> str:
        return f"{_GEMINI_API_BASE}/{self._model}:generateContent"

    def _post_parts(
        self,
        system_instruction: str,
        parts: list[dict[str, Any]],
        response_mime_type: str = "application/json",
    ) -> str:
        if not self.is_available():
            raise ProviderUnavailableError("Cle GEMINI_API_KEY non configuree.")

        payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": response_mime_type,
            },
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key or "",
        }

        try:
            if self._http_client is not None:
                resp = self._http_client.post(
                    self._endpoint_url(),
                    json=payload,
                    headers=headers,
                    timeout=self._timeout_seconds,
                )
            else:
                with httpx.Client(timeout=self._timeout_seconds) as client:
                    resp = client.post(
                        self._endpoint_url(),
                        json=payload,
                        headers=headers,
                    )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            safe_msg = redact_secrets(str(exc))
            raise ProviderUnavailableError(
                f"Appel Gemini echoue ou delai depasse: {safe_msg}"
            ) from exc

        usage = data.get("usageMetadata", {})
        if isinstance(usage, dict):
            self.last_token_count += int(usage.get("totalTokenCount", 0) or 0)

        candidates = data.get("candidates") or []
        if not candidates:
            raise ProviderOutputValidationError("Reponse Gemini sans candidat.")
        content_parts = candidates[0].get("content", {}).get("parts", [])
        text_chunks = [p.get("text", "") for p in content_parts if isinstance(p, dict)]
        combined = "".join(text_chunks).strip()
        if not combined:
            raise ProviderOutputValidationError("Reponse Gemini vide.")
        return combined

    def _generate_from_parts(
        self,
        system_instruction: str,
        parts: list[dict[str, Any]],
        response_model: type[TModel],
    ) -> TModel:
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            raw_text = self._post_parts(
                system_instruction=system_instruction,
                parts=parts,
                response_mime_type="application/json",
            )
            cleaned = raw_text.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.strip("`")
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:].strip()
            try:
                parsed = json.loads(cleaned)
                return response_model.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                if attempt < self._max_retries:
                    self.schema_retries += 1
                    logger.warning(
                        "Reponse Gemini JSON invalide (tentative %s/%s): %s",
                        attempt + 1,
                        self._max_retries + 1,
                        exc,
                    )
                    continue
                raise ProviderOutputValidationError(
                    f"Sortie Gemini rejetee apres validation Pydantic: {exc}"
                ) from exc
        raise ProviderOutputValidationError(f"Validation Gemini echouee: {last_error}")

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        return self._generate_from_parts(
            system_instruction=system_prompt,
            parts=[{"text": user_prompt}],
            response_model=response_model,
        )

    def analyze_image(self, image_path: Path) -> dict[str, Any]:
        """Analyze a real vehicle damage photo using Gemini multimodal vision."""
        ext = image_path.suffix.lower()
        mime = _MIME_MAP.get(ext)
        if not mime or not mime.startswith("image/"):
            raise ValueError(f"Format image non supporte par Gemini Vision: {ext}")

        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        system_prompt = (
            "Tu es un expert sinistre automobile. Analyse uniquement ce qui est visible "
            "sur l'image et retourne strictement un JSON conforme au schema : "
            '{"zone": str, "zone_code": "front"|"rear"|"left_side"|"unspecified", '
            '"damage_types": [str], "severity": "none"|"minor"|"moderate"|"major", '
            '"confidence": float (0..1), "description": str}. '
            "N'invente aucun dommage absent."
        )
        finding = self._generate_from_parts(
            system_instruction=system_prompt,
            parts=[
                {"text": "Identifie la zone du vehicule, les dommages visibles et la gravite."},
                {"inline_data": {"mime_type": mime, "data": encoded}},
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
            "capability_note": (
                f"Analyse visuelle multimodale par {self._model} (Gemini Vision) "
                "validee par schema Pydantic."
            ),
        }

    def extract_document(self, doc_path: Path) -> DocumentEstimateFinding:
        """Extract repair-estimate fields from native or scanned PDF/TXT via Gemini."""
        ext = doc_path.suffix.lower()
        mime = _MIME_MAP.get(ext, "application/pdf")
        if ext == ".txt":
            parts: list[dict[str, Any]] = [{"text": doc_path.read_text(encoding="utf-8")}]
        else:
            encoded = base64.b64encode(doc_path.read_bytes()).decode("ascii")
            parts = [
                {"text": "Extrais les champs structures de ce devis de reparation automobile."},
                {"inline_data": {"mime_type": mime, "data": encoded}},
            ]

        system_prompt = (
            "Tu es un extracteur documentaire d'assurance automobile. Retourne strictement "
            "un JSON avec les cles : "
            '{"reference": str|null, "vehicle": str|null, "zone_text": str|null, '
            '"zone_code": "front"|"rear"|"left_side"|"unspecified", '
            '"amount_eur": float|null, "estimate_date": "YYYY-MM-DD"|null, '
            '"confidence": float (0..1)}. Utilise null si un champ est absent.'
        )
        return self._generate_from_parts(
            system_instruction=system_prompt,
            parts=parts,
            response_model=DocumentEstimateFinding,
        )

    def draft_letter(self, context: dict[str, Any]) -> str:
        if not self.is_available():
            return self._fallback.draft_letter(context)

        class _LetterPayload(BaseModel):
            letter: str

        try:
            result = self.generate_structured(
                system_prompt=(
                    "Tu es un redacteur indemnisation automobile. Retourne uniquement un JSON "
                    '{"letter": "..."} en francais professionnel. N\'accuse jamais le client '
                    "de fraude et conserve exactement les montants, clauses et citations fournis."
                ),
                user_prompt=json.dumps(context, ensure_ascii=False),
                response_model=_LetterPayload,
            )
            return result.letter
        except (ProviderUnavailableError, ProviderOutputValidationError) as exc:
            logger.warning("Repli deterministe pour la redaction Gemini: %s", exc)
            return self._fallback.draft_letter(context)
