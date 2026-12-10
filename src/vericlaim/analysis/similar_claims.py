"""Vector similarity retrieval for historical/reference insurance claims."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from vericlaim.config import Settings
from vericlaim.ingestion import list_available_case_ids, load_claim_by_id, load_expected_results
from vericlaim.schemas import ClaimInput

_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")


class SimilarClaimMatch(BaseModel):
    """A single similar historical claim ranked by TF-IDF cosine similarity."""

    claim_id: str
    policy_id: str | None = None
    incident_type: str
    incident_date: str
    estimated_amount_eur: float | None = None
    description: str
    similarity_score: float = Field(ge=0.0, le=1.0)
    outcome_label: str
    shared_terms: list[str] = Field(default_factory=list)


def _amount_bucket(amount: float | None) -> str:
    if amount is None:
        return "amount_unknown"
    if amount < 1500:
        return "amount_low"
    if amount < 4500:
        return "amount_medium"
    return "amount_high"


def _claim_to_document(claim: ClaimInput) -> str:
    """Serialize structured claim attributes into a vectorizable text representation."""
    inc_type = (claim.incident.type or "collision").strip()
    parts = [
        f"type_{inc_type}",
        inc_type.replace("_", " "),
        claim.incident.description or "",
        claim.incident.location or "",
        claim.resolved_policy_id or "",
        _amount_bucket(claim.estimated_amount_eur),
    ]
    return " ".join(p for p in parts if p).strip().lower()


def _expected_outcome_label(expected: dict[str, Any] | None) -> str:
    if not expected:
        return "Dossier de démonstration (couvert)"
    if expected.get("route") == "fraud_review":
        return "Revue fraude (C-04)"
    if expected.get("route") == "human_review":
        return "Revue humaine (C-03)"
    if expected.get("coverage_decision") == "not_covered":
        return "Non couvert (C-02)"
    return "Couvert automatiquement"


class SimilarClaimsFinder:
    """Finds top-K similar reference claims using TF-IDF vector cosine similarity."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._entries: list[tuple[ClaimInput, dict[str, Any] | None, str]] = []
        expected_map = load_expected_results(settings.synthetic_dir / "expected-results.json")
        for cid in list_available_case_ids(settings):
            claim, _ = load_claim_by_id(cid, settings)
            self._entries.append((claim, expected_map.get(cid), _claim_to_document(claim)))

        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        corpus = [doc for _, _, doc in self._entries]
        self._matrix = self._vectorizer.fit_transform(corpus) if corpus else None

    def find_similar(
        self,
        query_claim: ClaimInput,
        top_k: int = 3,
        exclude_same_id: bool = True,
    ) -> list[SimilarClaimMatch]:
        """Return top-K most similar reference claims ranked by cosine similarity."""
        if not self._entries or self._matrix is None:
            return []

        query_doc = _claim_to_document(query_claim)
        query_vec = self._vectorizer.transform([query_doc])
        scores = cosine_similarity(query_vec, self._matrix)[0]

        query_tokens = set(_TOKEN_RE.findall(query_doc))
        ranked: list[SimilarClaimMatch] = []
        for idx, (ref_claim, exp, ref_doc) in enumerate(self._entries):
            if exclude_same_id and ref_claim.claim_id == query_claim.claim_id:
                continue
            raw_score = float(scores[idx])
            # Mild domain-aware bonus if incident type matches
            ref_type = ref_claim.incident.type or "collision"
            query_type = query_claim.incident.type or "collision"
            if ref_type == query_type:
                raw_score = min(1.0, raw_score + 0.15)
            ref_tokens = set(_TOKEN_RE.findall(ref_doc))
            shared = sorted(
                t
                for t in (query_tokens & ref_tokens)
                if not t.startswith(("type_", "amount_", "pol"))
            )[:5]
            ranked.append(
                SimilarClaimMatch(
                    claim_id=ref_claim.claim_id,
                    policy_id=ref_claim.resolved_policy_id,
                    incident_type=ref_type,
                    incident_date=ref_claim.incident.date,
                    estimated_amount_eur=ref_claim.estimated_amount_eur,
                    description=ref_claim.incident.description,
                    similarity_score=round(max(0.0, min(1.0, raw_score)), 4),
                    outcome_label=_expected_outcome_label(exp),
                    shared_terms=shared,
                )
            )

        ranked.sort(key=lambda item: item.similarity_score, reverse=True)
        return ranked[:top_k]
