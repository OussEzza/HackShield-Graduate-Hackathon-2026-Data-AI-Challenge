"""Optional OpenAI-compatible LLM provider with strict schema validation & retries."""

from __future__ import annotations

import json
import logging
from typing import Any, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from vericlaim.providers.base import (
    LLMProvider,
    ProviderOutputValidationError,
    ProviderUnavailableError,
)
from vericlaim.providers.local_provider import LocalDeterministicLLMProvider

logger = logging.getLogger("vericlaim.providers.openai")

TModel = TypeVar("TModel", bound=BaseModel)


class OpenAICompatibleProvider(LLMProvider):
    """Optional LLM provider enforcing Pydantic output validation and safe fallbacks."""

    name = "openai_compatible"

    def __init__(
        self,
        api_key: str | None,
        model: str | None,
        base_url: str | None = None,
        timeout_seconds: float = 15.0,
        max_retries: int = 1,
        client: Any | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._client = client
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
                "Fournisseur LLM externe non configure (LLM_API_KEY ou LLM_MODEL manquant)."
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
        client = self._get_client()
        last_error: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                completion = client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.0,
                    timeout=self._timeout_seconds,
                )
                raw_content = completion.choices[0].message.content
                if not raw_content or not isinstance(raw_content, str):
                    raise ProviderOutputValidationError("Reponse LLM vide ou non textuelle.")
                parsed = json.loads(raw_content)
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
                raise ProviderUnavailableError(
                    f"Fournisseur LLM indisponible ou delai depasse: {exc}"
                ) from exc

        raise ProviderOutputValidationError(f"Echec validation LLM: {last_error}")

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
