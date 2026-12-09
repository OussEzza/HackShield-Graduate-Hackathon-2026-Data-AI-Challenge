"""EvidenceStore builder and JSON Schema contract validator."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, ValidationError

from vericlaim.schemas import (
    ConsistencySummary,
    EvidenceItem,
    EvidenceStore,
    FraudSummary,
)


class EvidenceStoreValidationError(ValueError):
    """Raised when an EvidenceStore violates contracts/evidence-store.schema.json."""


def make_evidence_slug(raw: str) -> str:
    """Convert any filename or label into a valid lowercase evidence-id suffix."""
    slug = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
    return slug or "item"


class EvidenceStoreBuilder:
    """Incremental builder guaranteeing unique, schema-compliant evidence IDs."""

    def __init__(self, claim_id: str) -> None:
        self.claim_id = claim_id
        self._items: list[EvidenceItem] = []
        self._seen_ids: set[str] = set()

    def add(self, item: EvidenceItem) -> EvidenceItem:
        """Register an EvidenceItem, enforcing unique evidence_id values."""
        candidate_id = item.evidence_id
        if candidate_id in self._seen_ids:
            suffix = 2
            while f"{candidate_id}-{suffix}" in self._seen_ids:
                suffix += 1
            item = item.model_copy(update={"evidence_id": f"{candidate_id}-{suffix}"})
        self._seen_ids.add(item.evidence_id)
        self._items.append(item)
        return item

    def extend(self, items: list[EvidenceItem]) -> None:
        for item in items:
            self.add(item)

    def build(
        self,
        fraud: FraudSummary | None = None,
        consistency: ConsistencySummary | None = None,
    ) -> EvidenceStore:
        """Assemble an EvidenceStore instance."""
        return EvidenceStore(
            claim_id=self.claim_id,
            domain="auto",
            evidences=list(self._items),
            fraud=fraud or FraudSummary(score=0.0, signals=[]),
            consistency=consistency or ConsistencySummary(status="consistent", issues=[]),
        )


class EvidenceStoreValidator:
    """Validates EvidenceStore objects against contracts/evidence-store.schema.json."""

    def __init__(self, schema_path: Path) -> None:
        self._schema_path = schema_path
        self._schema: dict[str, Any] = json.loads(schema_path.read_text(encoding="utf-8"))
        self._validator = Draft202012Validator(self._schema)

    def validate(self, store: EvidenceStore) -> EvidenceStore:
        """Validate EvidenceStore against JSON Schema and uniqueness invariants."""
        payload = store.to_contract_dict()
        try:
            self._validator.validate(payload)
        except ValidationError as exc:
            raise EvidenceStoreValidationError(
                f"EvidenceStore non conforme au contrat {self._schema_path.name}: {exc.message}"
            ) from exc

        ids = [item.evidence_id for item in store.evidences]
        if len(ids) != len(set(ids)):
            raise EvidenceStoreValidationError(
                "Identifiants evidence_id dupliques detectes dans l'EvidenceStore."
            )
        return store
