"""Strict citation validator guaranteeing zero invented evidence or clause IDs."""

from __future__ import annotations

import re
from dataclasses import dataclass

from vericlaim.schemas import DecisionResult, EvidenceStore

_EVIDENCE_ID_RE = re.compile(r"^ev-[a-z0-9-]+$")
_CLAUSE_ID_RE = re.compile(r"^C-\d{2}$")


@dataclass(frozen=True)
class CitationValidationResult:
    """Validation result returned by validate_decision_citations."""

    is_valid: bool
    missing_evidence_ids: list[str]
    missing_clause_ids: list[str]
    unknown_format_ids: list[str]
    error_message: str | None = None


def validate_decision_citations(
    decision: DecisionResult,
    evidence_store: EvidenceStore,
    valid_clause_ids: set[str],
) -> CitationValidationResult:
    """Verify that every citation in DecisionResult exists in EvidenceStore or contract corpus."""
    if not decision.citations:
        return CitationValidationResult(
            is_valid=False,
            missing_evidence_ids=[],
            missing_clause_ids=[],
            unknown_format_ids=[],
            error_message="Decision rejetee (citation_invalid) : aucune citation fournie.",
        )

    known_ev_ids = evidence_store.evidence_ids()
    missing_ev: list[str] = []
    missing_clauses: list[str] = []
    unknown_fmt: list[str] = []

    for cid in decision.citations:
        if _EVIDENCE_ID_RE.match(cid):
            if cid not in known_ev_ids:
                missing_ev.append(cid)
        elif _CLAUSE_ID_RE.match(cid):
            if cid not in valid_clause_ids:
                missing_clauses.append(cid)
        else:
            unknown_fmt.append(cid)

    if missing_ev or missing_clauses or unknown_fmt:
        details: list[str] = []
        if missing_ev:
            details.append(f"evidence_id inexistant(s): {missing_ev}")
        if missing_clauses:
            details.append(f"clause(s) inexistante(s): {missing_clauses}")
        if unknown_fmt:
            details.append(f"format(s) inconnu(s): {unknown_fmt}")
        return CitationValidationResult(
            is_valid=False,
            missing_evidence_ids=missing_ev,
            missing_clause_ids=missing_clauses,
            unknown_format_ids=unknown_fmt,
            error_message="Decision rejetee (citation_invalid) : " + "; ".join(details),
        )

    return CitationValidationResult(
        is_valid=True,
        missing_evidence_ids=[],
        missing_clause_ids=[],
        unknown_format_ids=[],
    )
