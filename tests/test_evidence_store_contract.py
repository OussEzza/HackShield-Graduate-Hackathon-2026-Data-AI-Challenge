"""Tests validating EvidenceStore compliance with contracts/evidence-store.schema.json."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from vericlaim.config import Settings
from vericlaim.evidence_store import EvidenceStoreValidationError, EvidenceStoreValidator
from vericlaim.ingestion import list_available_case_ids, load_claim_by_id
from vericlaim.pipeline import VeriClaimOrchestrator
from vericlaim.schemas import EvidenceItem, EvidenceStore


def test_every_builtin_case_produces_schema_valid_evidence_store() -> None:
    settings = Settings()
    orchestrator = VeriClaimOrchestrator(settings)
    validator = EvidenceStoreValidator(settings.schema_path)

    for cid in list_available_case_ids(settings):
        claim, base_dir = load_claim_by_id(cid, settings)
        report = orchestrator.process_claim(claim, base_dir=base_dir)
        validated = validator.validate(report.evidence_store)
        assert validated.claim_id == cid


def test_duplicate_evidence_ids_are_rejected_by_validator() -> None:
    settings = Settings()
    validator = EvidenceStoreValidator(settings.schema_path)
    store = EvidenceStore(
        claim_id="CLM-DUP-001",
        evidences=[
            EvidenceItem(
                evidence_id="ev-form-date",
                source_type="form",
                source_ref="claim.json#/incident/date",
                claim="Date 1",
                confidence=1.0,
            ),
            EvidenceItem(
                evidence_id="ev-form-date",
                source_type="form",
                source_ref="claim.json#/incident/date",
                claim="Date 2",
                confidence=1.0,
            ),
        ],
    )
    with pytest.raises(EvidenceStoreValidationError):
        validator.validate(store)


def test_invalid_evidence_id_pattern_rejected() -> None:
    with pytest.raises(ValidationError):
        EvidenceItem(
            evidence_id="BAD_ID",
            source_type="form",
            source_ref="claim.json",
            claim="Invalid ID",
            confidence=0.9,
        )
