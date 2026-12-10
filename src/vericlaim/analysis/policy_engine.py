"""Contract clause retrieval and coverage eligibility analyzer (EvidenceStore-only)."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from vericlaim.analysis.policy_rag import ClauseRetrievalScore, HybridPolicyRAG
from vericlaim.evidence_store import EvidenceStoreBuilder, make_evidence_slug
from vericlaim.schemas import (
    EvidenceItem,
    EvidenceStore,
    PolicyAnalysisResult,
    PolicyClause,
    PolicyRecord,
)

_CLAUSE_HEADER_RE = re.compile(r"^##\s+Clause\s+(C-\d{2})\s*[-\u2013]\s*(.+)$", re.MULTILINE)

_COVERAGE_ALIASES: dict[str, str] = {
    "dommages collision": "collision_damage",
    "collision": "collision_damage",
    "collision_damage": "collision_damage",
    "theft": "theft",
    "vol": "theft",
    "glass": "glass",
    "bris de glace": "glass",
    "third_party_liability": "third_party_liability",
    "responsabilite civile": "third_party_liability",
}


def load_contract_clauses(contract_path: Path) -> list[PolicyClause]:
    """Parse structured PolicyClause entries from the markdown policy corpus."""
    content = contract_path.read_text(encoding="utf-8")
    matches = list(_CLAUSE_HEADER_RE.finditer(content))
    clauses: list[PolicyClause] = []
    for idx, match in enumerate(matches):
        clause_id = match.group(1).strip()
        title = match.group(2).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(content)
        body = " ".join(
            line.strip() for line in content[start:end].strip().splitlines() if line.strip()
        )
        clauses.append(PolicyClause(clause_id=clause_id, title=title, text=body))
    return clauses


def normalize_coverage_tokens(raw_coverages: list[str]) -> set[str]:
    """Normalize French/English coverage labels to canonical identifiers."""
    normalized: set[str] = set()
    for cov in raw_coverages:
        for part in re.split(r"[,;]+", cov):
            key = part.strip().lower()
            if key:
                normalized.add(_COVERAGE_ALIASES.get(key, key))
    return normalized


class PolicyAnalyzer:
    """Retrieves exact policy clauses via Hybrid RAG (BM25 + TF-IDF + RRF) + deterministic rules.

    Hybrid lexical retrieval surfaces relevant clauses transparently while deterministic
    rule checks guarantee zero hallucinated clauses, exclusions, or deductibles.
    """

    def __init__(self, clauses: list[PolicyClause], policies: dict[str, PolicyRecord]) -> None:
        self._clauses_by_id: dict[str, PolicyClause] = {c.clause_id: c for c in clauses}
        self._clauses: list[PolicyClause] = clauses
        self._policies: dict[str, PolicyRecord] = policies
        self._rag = HybridPolicyRAG(clauses)

    @property
    def valid_clause_ids(self) -> set[str]:
        return set(self._clauses_by_id.keys())

    def retrieve_clause_scores(self, query_text: str) -> dict[str, ClauseRetrievalScore]:
        """Return BM25, TF-IDF, and RRF scores for each contract clause."""
        return self._rag.retrieve(query_text)

    def rank_clauses(self, query_text: str) -> dict[str, float]:
        """Compute hybrid RRF relevance scores for each contract clause."""
        scores = self._rag.retrieve(query_text)
        return {cid: item.rrf_score for cid, item in scores.items()}

    def resolve_policy(
        self,
        policy_id: str | None,
        inline_policy: PolicyRecord | None = None,
    ) -> PolicyRecord | None:
        """Resolve a PolicyRecord from the catalog or validated inline metadata."""
        if policy_id and policy_id in self._policies:
            return self._policies[policy_id]
        if inline_policy is not None:
            return inline_policy
        return None

    def register_policy_evidence(
        self,
        builder: EvidenceStoreBuilder,
        policy: PolicyRecord | None,
        incident_type: str,
        missing_evidence_reasons: list[str],
    ) -> list[EvidenceItem]:
        """Record verified policy metadata inside the EvidenceStore before arbitration."""
        added: list[EvidenceItem] = []
        if policy is None:
            added.append(
                builder.add(
                    EvidenceItem(
                        evidence_id="ev-policy-missing",
                        source_type="contract",
                        source_ref="policies.json#missing",
                        claim=(
                            "Aucune police d'assurance correspondante trouvee dans le referentiel."
                        ),
                        confidence=0.95,
                        attributes={"policy_found": False},
                    )
                )
            )
            return added

        cov_tokens = sorted(normalize_coverage_tokens(policy.coverage))
        slug = make_evidence_slug(policy.policy_id)
        if f"ev-policy-{slug}" not in builder._seen_ids:
            added.append(
                builder.add(
                    EvidenceItem(
                        evidence_id=f"ev-policy-{slug}",
                        source_type="contract",
                        source_ref=f"policies.json#{policy.policy_id}",
                        claim=(
                            f"Police {policy.policy_id} ({policy.product}) : "
                            f"garanties {cov_tokens}, franchise {policy.deductible_eur:.0f} EUR, "
                            f"validite {policy.effective_from or 'N/A'} au "
                            f"{policy.effective_to or 'N/A'}."
                        ),
                        confidence=0.98,
                        attributes={
                            "policy_id": policy.policy_id,
                            "product": policy.product,
                            "effective_from": policy.effective_from,
                            "effective_to": policy.effective_to,
                            "coverage": cov_tokens,
                            "deductible_eur": policy.deductible_eur,
                        },
                    )
                )
            )

        # Register clause match hints only from real parsed contract clauses
        if (
            incident_type == "collision"
            and "C-01" in self._clauses_by_id
            and "ev-contract-c-01" not in builder._seen_ids
        ):
            c1 = self._clauses_by_id["C-01"]
            added.append(
                builder.add(
                    EvidenceItem(
                        evidence_id="ev-contract-c-01",
                        source_type="contract",
                        source_ref="auto-policy-synthetic.md#C-01",
                        claim=f"Clause C-01 ({c1.title}) : {c1.text}",
                        confidence=0.97,
                        attributes={"clause_id": "C-01"},
                    )
                )
            )
        if (
            incident_type == "mechanical_failure"
            and "C-02" in self._clauses_by_id
            and "ev-contract-c-02" not in builder._seen_ids
        ):
            c2 = self._clauses_by_id["C-02"]
            added.append(
                builder.add(
                    EvidenceItem(
                        evidence_id="ev-contract-c-02",
                        source_type="contract",
                        source_ref="auto-policy-synthetic.md#C-02",
                        claim=f"Clause C-02 ({c2.title}) : {c2.text}",
                        confidence=0.99,
                        attributes={"clause_id": "C-02"},
                    )
                )
            )
        if (
            missing_evidence_reasons
            and "C-03" in self._clauses_by_id
            and "ev-contract-c-03" not in builder._seen_ids
        ):
            c3 = self._clauses_by_id["C-03"]
            added.append(
                builder.add(
                    EvidenceItem(
                        evidence_id="ev-contract-c-03",
                        source_type="contract",
                        source_ref="auto-policy-synthetic.md#C-03",
                        claim=f"Clause C-03 ({c3.title}) : {c3.text}",
                        confidence=0.98,
                        attributes={"clause_id": "C-03", "reasons": missing_evidence_reasons},
                    )
                )
            )
        return added

    def analyze(self, store: EvidenceStore) -> PolicyAnalysisResult:
        """Analyze coverage, exclusions, and deductible strictly from EvidenceStore."""
        incident_type = "unspecified"
        incident_date_str: str | None = None
        description = ""
        estimate_amount: float | None = None
        has_image_evidence = False
        has_estimate_evidence = False
        policy_attrs: dict[str, object] = {}

        for ev in store.evidences:
            if ev.evidence_id == "ev-form-incident-type":
                incident_type = str(ev.attributes.get("incident_type", "unspecified"))
                description = str(ev.attributes.get("description", ""))
            elif ev.evidence_id == "ev-form-incident-date":
                incident_date_str = str(ev.attributes.get("incident_date", "")) or None
            elif ev.evidence_id == "ev-pdf-estimate-amount":
                raw_amt = ev.attributes.get("amount_eur")
                if isinstance(raw_amt, (int, float)):
                    estimate_amount = float(raw_amt)
                    has_estimate_evidence = True
            elif ev.source_type == "image" and ev.attributes.get("quality_passed", True):
                has_image_evidence = True
            elif ev.source_type == "contract" and "policy_id" in ev.attributes:
                policy_attrs = dict(ev.attributes)

        if not policy_attrs:
            return PolicyAnalysisResult(
                policy_found=False,
                is_covered=False,
                is_excluded=False,
                missing_required_evidence=True,
                missing_evidence_reasons=["Police d'assurance absente de l'EvidenceStore."],
                rationale="Impossible de verifier les garanties sans police d'assurance valide.",
            )

        policy_id = str(policy_attrs["policy_id"])
        coverages = set(str(c) for c in policy_attrs.get("coverage", []))
        deductible = float(policy_attrs.get("deductible_eur", 0.0))
        eff_from = policy_attrs.get("effective_from")
        eff_to = policy_attrs.get("effective_to")

        active_on_date: bool | None = None
        if incident_date_str and eff_from and eff_to:
            try:
                inc_d = date.fromisoformat(incident_date_str)
                active_on_date = (
                    date.fromisoformat(str(eff_from)) <= inc_d <= date.fromisoformat(str(eff_to))
                )
            except ValueError:
                active_on_date = None

        query = f"{incident_type} {description} collision mechanical failure evidence deductible"
        rag_scores = self.retrieve_clause_scores(query)

        missing_reasons: list[str] = []
        if incident_type == "collision":
            if not has_estimate_evidence:
                missing_reasons.append("Devis de reparation PDF/texte manquant.")
            if not has_image_evidence:
                missing_reasons.append("Preuve visuelle exploitable des dommages manquante.")

        is_excluded = False
        is_covered = False
        cited_ids: list[str] = []
        eligible_amount: float | None = None
        rationale_parts: list[str] = []

        if incident_type == "mechanical_failure" or (
            incident_type != "collision" and "collision_damage" not in coverages
        ):
            is_excluded = True
            if "C-02" in self._clauses_by_id:
                cited_ids.append("C-02")
            rationale_parts.append(
                f"Sinistre '{incident_type}' exclu de la garantie collision (clause C-02)."
            )
            eligible_amount = 0.0
        elif incident_type == "collision":
            if "collision_damage" not in coverages:
                is_excluded = True
                if "C-01" in self._clauses_by_id:
                    cited_ids.append("C-01")
                rationale_parts.append("La police souscrite ne contient pas la garantie collision.")
                eligible_amount = 0.0
            else:
                if "C-01" in self._clauses_by_id:
                    cited_ids.append("C-01")
                if active_on_date is False:
                    is_excluded = True
                    rationale_parts.append(
                        f"Date de sinistre ({incident_date_str}) hors periode de validite "
                        f"({eff_from} - {eff_to})."
                    )
                    eligible_amount = 0.0
                elif missing_reasons:
                    if "C-03" in self._clauses_by_id:
                        cited_ids.append("C-03")
                    rationale_parts.append(
                        "Pieces justificatives obligatoires manquantes : "
                        + " ".join(missing_reasons)
                    )
                else:
                    is_covered = True
                    if "C-05" in self._clauses_by_id:
                        cited_ids.append("C-05")
                    if estimate_amount is not None:
                        eligible_amount = max(0.0, round(estimate_amount - deductible, 2))
                        rationale_parts.append(
                            f"Collision couverte (C-01). Montant eligible = "
                            f"{estimate_amount:.0f} EUR - franchise {deductible:.0f} EUR = "
                            f"{eligible_amount:.0f} EUR (C-05)."
                        )
        else:
            missing_reasons.append("Nature du sinistre indeterminee.")
            if "C-03" in self._clauses_by_id:
                cited_ids.append("C-03")
            rationale_parts.append(
                "Nature du sinistre insuffisamment precisee pour arbitrage auto."
            )

        matched_clauses = [
            self._clauses_by_id[cid].model_copy(
                update={
                    "relevance_score": rag_scores[cid].rrf_score if cid in rag_scores else 0.0,
                    "bm25_score": rag_scores[cid].bm25_score if cid in rag_scores else 0.0,
                    "tfidf_score": rag_scores[cid].tfidf_score if cid in rag_scores else 0.0,
                    "rrf_score": rag_scores[cid].rrf_score if cid in rag_scores else 0.0,
                }
            )
            for cid in cited_ids
            if cid in self._clauses_by_id
        ]
        # Also include top hybrid RAG scored clause if not already present for traceability
        if not matched_clauses and self._clauses:
            top_clause = max(
                self._clauses,
                key=lambda c: (
                    rag_scores[c.clause_id].rrf_score if c.clause_id in rag_scores else 0.0
                ),
            )
            top_score = rag_scores.get(top_clause.clause_id)
            matched_clauses.append(
                top_clause.model_copy(
                    update={
                        "relevance_score": top_score.rrf_score if top_score else 0.0,
                        "bm25_score": top_score.bm25_score if top_score else 0.0,
                        "tfidf_score": top_score.tfidf_score if top_score else 0.0,
                        "rrf_score": top_score.rrf_score if top_score else 0.0,
                    }
                )
            )

        return PolicyAnalysisResult(
            policy_found=True,
            policy_id=policy_id,
            policy_active_on_incident_date=active_on_date,
            is_covered=is_covered,
            is_excluded=is_excluded,
            missing_required_evidence=bool(missing_reasons),
            missing_evidence_reasons=missing_reasons,
            matched_clauses=matched_clauses,
            cited_clause_ids=cited_ids,
            deductible_eur=deductible,
            repair_estimate_eur=estimate_amount,
            eligible_amount_eur=eligible_amount,
            rationale=" ".join(rationale_parts),
        )
