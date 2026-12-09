"""Loaders for starter sample-claim, synthetic-dataset, and custom claim directories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vericlaim.config import Settings
from vericlaim.schemas import ClaimInput, PolicyRecord


def load_policies_catalog(policies_path: Path) -> dict[str, PolicyRecord]:
    """Load synthetic insurance policies keyed by policy_id."""
    if not policies_path.exists():
        return {}
    raw = json.loads(policies_path.read_text(encoding="utf-8"))
    catalog: dict[str, PolicyRecord] = {}
    for entry in raw:
        record = PolicyRecord.model_validate(entry)
        catalog[record.policy_id] = record
    return catalog


def load_expected_results(expected_path: Path) -> dict[str, dict[str, Any]]:
    """Load ground-truth expected results keyed by claim_id."""
    if not expected_path.exists():
        return {}
    raw = json.loads(expected_path.read_text(encoding="utf-8"))
    return {entry["claim_id"]: entry for entry in raw}


def load_synthetic_claims(settings: Settings) -> list[tuple[ClaimInput, Path]]:
    """Load all cases from data/synthetic-dataset/claims.json."""
    claims_file = settings.synthetic_dir / "claims.json"
    raw = json.loads(claims_file.read_text(encoding="utf-8"))
    return [(ClaimInput.model_validate(item), settings.synthetic_dir) for item in raw]


def load_claim_by_id(claim_id: str, settings: Settings) -> tuple[ClaimInput, Path]:
    """Load either CLM-DEMO-001 or one of CLM-SYN-001..004 by ID."""
    if claim_id == "CLM-DEMO-001":
        demo_file = settings.sample_claim_dir / "claim.json"
        raw = json.loads(demo_file.read_text(encoding="utf-8"))
        return ClaimInput.model_validate(raw), settings.sample_claim_dir

    for claim, base_dir in load_synthetic_claims(settings):
        if claim.claim_id == claim_id:
            return claim, base_dir

    raise KeyError(f"Dossier inconnu: {claim_id}")


def list_available_case_ids(settings: Settings) -> list[str]:
    """Return ordered list of built-in claim IDs."""
    ids = ["CLM-DEMO-001"]
    ids.extend(claim.claim_id for claim, _ in load_synthetic_claims(settings))
    return ids
