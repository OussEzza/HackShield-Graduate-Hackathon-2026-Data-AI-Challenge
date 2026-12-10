"""Blind arbiter: decides strictly from validated EvidenceStore without raw document access."""

from __future__ import annotations

from vericlaim.config import DECISION_THRESHOLDS
from vericlaim.decision.citation_validator import validate_decision_citations
from vericlaim.schemas import (
    ConsistencyReport,
    DecisionResult,
    EvidenceStore,
    FraudAssessment,
    PipelineErrorCode,
    PolicyAnalysisResult,
)


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


class BlindArbiter:
    """Pure EvidenceStore-only claim arbiter.

    Architectural invariant: this module never imports filesystem, PDF, or image
    libraries and never receives raw document paths.
    """

    def __init__(self, valid_clause_ids: set[str]) -> None:
        self._valid_clause_ids = set(valid_clause_ids)

    def decide(
        self,
        evidence_store: EvidenceStore,
        policy_analysis: PolicyAnalysisResult,
        fraud_assessment: FraudAssessment,
        consistency: ConsistencyReport,
        extraction_errors: list[PipelineErrorCode] | None = None,
    ) -> DecisionResult:
        errors: list[PipelineErrorCode] = list(extraction_errors or [])
        all_ev_ids = [ev.evidence_id for ev in evidence_store.evidences]
        ev_set = set(all_ev_ids)

        mean_conf = (
            round(
                sum(ev.confidence for ev in evidence_store.evidences)
                / len(evidence_store.evidences),
                4,
            )
            if evidence_store.evidences
            else 0.0
        )

        # Base supporting evidence citations (always existing inside EvidenceStore)
        base_ev = [
            eid
            for eid in (
                "ev-form-incident-date",
                "ev-form-incident-type",
                "ev-form-declared-amount",
                "ev-pdf-estimate-amount",
                "ev-pdf-estimate-date",
            )
            if eid in ev_set
        ]
        image_ev = [ev.evidence_id for ev in evidence_store.evidences if ev.source_type == "image"]
        policy_ev = [
            ev.evidence_id
            for ev in evidence_store.evidences
            if ev.source_type == "contract" and "policy_id" in ev.attributes
        ]
        signal_ev = [
            eid for sig in fraud_assessment.signals for eid in sig.evidence_ids if eid in ev_set
        ]

        blocking_errors = [
            e for e in errors if e in {"invalid_input", "low_quality", "extraction_failed"}
        ]

        # 1. Blocking input/extraction/quality error -> conservative human review
        if blocking_errors or not evidence_store.evidences:
            if "needs_human_review" not in errors:
                errors.append("needs_human_review")
            ev_cites = _dedupe_preserve_order(base_ev + image_ev + policy_ev) or all_ev_ids[:2]
            clause_cites = [
                cid for cid in policy_analysis.cited_clause_ids if cid in self._valid_clause_ids
            ]
            if not clause_cites and "C-03" in self._valid_clause_ids:
                clause_cites.append("C-03")
            decision = DecisionResult(
                claim_id=evidence_store.claim_id,
                decision="human_review",
                coverage_decision="undetermined",
                route="human_review",
                fraud_score=fraud_assessment.score,
                fraud_risk=fraud_assessment.risk_level,
                fraud_signals=fraud_assessment.summary_signals,
                eligible_amount_eur=None,
                citations=_dedupe_preserve_order(ev_cites + clause_cites),
                evidence_citations=ev_cites,
                policy_citations=clause_cites,
                confidence=min(mean_conf, 0.55),
                needs_human_review=True,
                error_states=_dedupe_preserve_order(errors),  # type: ignore[arg-type]
                explanation=(
                    "Revue humaine requise : erreur d'entree, de qualite ou d'extraction "
                    f"({', '.join(blocking_errors) or 'preuves insuffisantes'})."
                ),
            )
            return self._enforce_citations(decision, evidence_store)

        # 2. High fraud risk -> fraud_review (never auto-accuse or auto-pay)
        if fraud_assessment.risk_level == "high":
            if "needs_human_review" not in errors:
                errors.append("needs_human_review")
            clause_cites = _dedupe_preserve_order(
                [cid for cid in policy_analysis.cited_clause_ids if cid in self._valid_clause_ids]
                + (["C-04"] if "C-04" in self._valid_clause_ids else [])
            )
            ev_cites = _dedupe_preserve_order(signal_ev + base_ev + image_ev + policy_ev)
            decision = DecisionResult(
                claim_id=evidence_store.claim_id,
                decision="human_review",
                coverage_decision="undetermined",
                route="fraud_review",
                fraud_score=fraud_assessment.score,
                fraud_risk=fraud_assessment.risk_level,
                fraud_signals=fraud_assessment.summary_signals,
                eligible_amount_eur=None,
                citations=_dedupe_preserve_order(ev_cites + clause_cites),
                evidence_citations=ev_cites,
                policy_citations=clause_cites,
                confidence=min(mean_conf, 0.85),
                needs_human_review=True,
                error_states=_dedupe_preserve_order(errors),  # type: ignore[arg-type]
                explanation=(
                    "Orientation vers une revue fraude (C-04) en raison de contradictions "
                    "materielles entre pieces. Les signaux releves ne constituent pas une "
                    "preuve de fraude sans verification humaine."
                ),
            )
            return self._enforce_citations(decision, evidence_store)

        # 3. Excluded peril (e.g., mechanical failure without collision, C-02)
        if policy_analysis.is_excluded:
            clause_cites = _dedupe_preserve_order(
                [cid for cid in policy_analysis.cited_clause_ids if cid in self._valid_clause_ids]
            )
            ev_cites = _dedupe_preserve_order(base_ev + policy_ev + image_ev)
            decision = DecisionResult(
                claim_id=evidence_store.claim_id,
                decision="not_covered",
                coverage_decision="not_covered",
                route="automatic",
                fraud_score=fraud_assessment.score,
                fraud_risk=fraud_assessment.risk_level,
                fraud_signals=fraud_assessment.summary_signals,
                eligible_amount_eur=0.0,
                citations=_dedupe_preserve_order(ev_cites + clause_cites),
                evidence_citations=ev_cites,
                policy_citations=clause_cites,
                confidence=round(min(0.95, mean_conf), 4),
                needs_human_review=False,
                error_states=errors,
                explanation=policy_analysis.rationale,
            )
            return self._enforce_citations(decision, evidence_store)

        # 4. Missing mandatory evidence (C-03) -> human_review
        if policy_analysis.missing_required_evidence:
            if "needs_human_review" not in errors:
                errors.append("needs_human_review")
            clause_cites = _dedupe_preserve_order(
                [cid for cid in policy_analysis.cited_clause_ids if cid in self._valid_clause_ids]
                + (["C-03"] if "C-03" in self._valid_clause_ids else [])
            )
            ev_cites = _dedupe_preserve_order(base_ev + image_ev + policy_ev)
            decision = DecisionResult(
                claim_id=evidence_store.claim_id,
                decision="human_review",
                coverage_decision="undetermined",
                route="human_review",
                fraud_score=fraud_assessment.score,
                fraud_risk=fraud_assessment.risk_level,
                fraud_signals=fraud_assessment.summary_signals,
                eligible_amount_eur=None,
                citations=_dedupe_preserve_order(ev_cites + clause_cites),
                evidence_citations=ev_cites,
                policy_citations=clause_cites,
                confidence=min(mean_conf, 0.72),
                needs_human_review=True,
                error_states=_dedupe_preserve_order(errors),  # type: ignore[arg-type]
                explanation=(
                    "Revue humaine requise (C-03) : "
                    + " ".join(policy_analysis.missing_evidence_reasons)
                ),
            )
            return self._enforce_citations(decision, evidence_store)

        # 5. Medium fraud risk, inconsistency, or low extraction confidence -> human_review
        if (
            fraud_assessment.risk_level == "medium"
            or fraud_assessment.score > DECISION_THRESHOLDS.max_auto_fraud_score
            or consistency.status != "consistent"
            or mean_conf < DECISION_THRESHOLDS.min_auto_confidence
            or not policy_analysis.is_covered
        ):
            if "needs_human_review" not in errors:
                errors.append("needs_human_review")
            clause_cites = _dedupe_preserve_order(
                [cid for cid in policy_analysis.cited_clause_ids if cid in self._valid_clause_ids]
                + (
                    ["C-04"]
                    if fraud_assessment.risk_level == "medium" and "C-04" in self._valid_clause_ids
                    else []
                )
            )
            ev_cites = _dedupe_preserve_order(signal_ev + base_ev + image_ev + policy_ev)
            reasons: list[str] = []
            if (
                fraud_assessment.risk_level == "medium"
                or fraud_assessment.score > DECISION_THRESHOLDS.max_auto_fraud_score
            ):
                reasons.append(f"risque modere ({fraud_assessment.score:.2f})")
            if consistency.status != "consistent":
                issue_detail = (
                    f" : {consistency.summary_issues[0]}" if consistency.summary_issues else ""
                )
                reasons.append(f"coherence '{consistency.status}'{issue_detail}")
            if mean_conf < DECISION_THRESHOLDS.min_auto_confidence:
                reasons.append(
                    f"confiance d'extraction ({mean_conf:.2f} < "
                    f"{DECISION_THRESHOLDS.min_auto_confidence:.2f})"
                )
            if not policy_analysis.is_covered:
                reasons.append("couverture contractuelle non confirmee")
            reason_text = "; ".join(reasons) if reasons else "verification prudente requise"
            decision = DecisionResult(
                claim_id=evidence_store.claim_id,
                decision="human_review",
                coverage_decision="undetermined",
                route="human_review",
                fraud_score=fraud_assessment.score,
                fraud_risk=fraud_assessment.risk_level,
                fraud_signals=fraud_assessment.summary_signals,
                eligible_amount_eur=None,
                citations=_dedupe_preserve_order(ev_cites + clause_cites),
                evidence_citations=ev_cites,
                policy_citations=clause_cites,
                confidence=round(min(mean_conf, 0.78), 4),
                needs_human_review=True,
                error_states=_dedupe_preserve_order(errors),  # type: ignore[arg-type]
                explanation=(f"Revue humaine requise par prudence ({reason_text})."),
            )
            return self._enforce_citations(decision, evidence_store)

        # 6. Covered automatic decision (consistent, low fraud risk, complete evidence)
        clause_cites = _dedupe_preserve_order(
            [cid for cid in policy_analysis.cited_clause_ids if cid in self._valid_clause_ids]
        )
        ev_cites = _dedupe_preserve_order(base_ev + image_ev + policy_ev)
        decision = DecisionResult(
            claim_id=evidence_store.claim_id,
            decision="covered",
            coverage_decision="covered",
            route="automatic",
            fraud_score=fraud_assessment.score,
            fraud_risk="low",
            fraud_signals=fraud_assessment.summary_signals,
            eligible_amount_eur=policy_analysis.eligible_amount_eur,
            citations=_dedupe_preserve_order(ev_cites + clause_cites),
            evidence_citations=ev_cites,
            policy_citations=clause_cites,
            confidence=round(min(0.95, mean_conf), 4),
            needs_human_review=False,
            error_states=errors,
            explanation=policy_analysis.rationale,
        )
        return self._enforce_citations(decision, evidence_store)

    def _enforce_citations(
        self,
        decision: DecisionResult,
        evidence_store: EvidenceStore,
    ) -> DecisionResult:
        """Validate every citation before returning a decision; fail closed on invalid IDs."""
        check = validate_decision_citations(decision, evidence_store, self._valid_clause_ids)
        if check.is_valid:
            return decision

        fallback_ev = [ev.evidence_id for ev in evidence_store.evidences[:2]]
        errors = _dedupe_preserve_order(
            [*decision.error_states, "citation_invalid", "needs_human_review"]
        )
        return decision.model_copy(
            update={
                "decision": "human_review",
                "coverage_decision": "undetermined",
                "route": "human_review",
                "eligible_amount_eur": None,
                "citations": fallback_ev,
                "evidence_citations": fallback_ev,
                "policy_citations": [],
                "needs_human_review": True,
                "error_states": errors,
                "explanation": check.error_message or "Rejet suite a une citation invalide.",
            }
        )
