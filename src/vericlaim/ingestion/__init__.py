"""Ingestion package exports."""

from vericlaim.ingestion.classifier import ModalityKind, classify_attachment, classify_claim_domain
from vericlaim.ingestion.loader import (
    list_available_case_ids,
    load_claim_by_id,
    load_expected_results,
    load_policies_catalog,
    load_synthetic_claims,
)
from vericlaim.ingestion.validator import ClaimValidationResult, validate_claim_input

__all__ = [
    "ClaimValidationResult",
    "ModalityKind",
    "classify_attachment",
    "classify_claim_domain",
    "list_available_case_ids",
    "load_claim_by_id",
    "load_expected_results",
    "load_policies_catalog",
    "load_synthetic_claims",
    "validate_claim_input",
]
