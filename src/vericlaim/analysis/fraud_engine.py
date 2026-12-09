"""Explainable weighted fraud-risk scoring engine (EvidenceStore-only)."""

from __future__ import annotations

from datetime import date

from vericlaim.config import FRAUD_SCORING
from vericlaim.schemas import (
    ConsistencyReport,
    EvidenceStore,
    FraudAssessment,
    FraudRiskLevel,
    FraudSignalDetail,
    PolicyAnalysisResult,
)


class FraudRiskEngine:
    """Computes an explainable fraud-risk score solely from EvidenceStore and policy state.

    Every signal captures its identifier, human-readable description, supporting
    evidence IDs, severity, base weight, and exact score contribution.
    """

    def evaluate(
        self,
        store: EvidenceStore,
        policy_analysis: PolicyAnalysisResult,
        consistency: ConsistencyReport,
    ) -> FraudAssessment:
        if policy_analysis.missing_required_evidence and not policy_analysis.is_excluded:
            # Clause C-03: missing evidence requires human review, not a fraud accusation
            has_contradiction = any(i.severity == "contradiction" for i in consistency.issues)
            if not has_contradiction:
                msg = (
                    "Donnees insuffisantes pour evaluer completement le risque de fraude "
                    "(piece justificative manquante, clause C-03). L'absence de piece ne "
                    "prouve pas une fraude."
                )
                return FraudAssessment(
                    score=0.20,
                    risk_level="unknown",
                    signals=[],
                    summary_signals=[msg],
                )

        signals: list[FraudSignalDetail] = []
        exposure_factor = (
            FRAUD_SCORING.excluded_peril_exposure_factor if policy_analysis.is_excluded else 1.0
        )

        inc_date_ev = store.get_evidence("ev-form-incident-date")
        inc_type_ev = store.get_evidence("ev-form-incident-type")
        decl_amt_ev = store.get_evidence("ev-form-declared-amount")
        est_amt_ev = store.get_evidence("ev-pdf-estimate-amount")

        # Map consistency issues directly to documented fraud signals
        for issue in consistency.issues:
            if issue.issue_id == "CONS-BACKDATED-ESTIMATE":
                weight = FRAUD_SCORING.backdated_estimate_weight
                signals.append(
                    FraudSignalDetail(
                        signal_id="SIG_BACKDATED_ESTIMATE",
                        description=issue.description,
                        evidence_ids=issue.evidence_ids,
                        severity="high",
                        weight=weight,
                        contribution=round(weight * exposure_factor, 4),
                    )
                )
            elif issue.issue_id == "CONS-AMOUNT-SEVERE-MISMATCH":
                weight = FRAUD_SCORING.severe_amount_inflation_weight
                signals.append(
                    FraudSignalDetail(
                        signal_id="SIG_SEVERE_AMOUNT_INFLATION",
                        description=issue.description,
                        evidence_ids=issue.evidence_ids,
                        severity="high",
                        weight=weight,
                        contribution=round(weight * exposure_factor, 4),
                    )
                )
            elif issue.issue_id == "CONS-AMOUNT-MODERATE-MISMATCH":
                weight = FRAUD_SCORING.moderate_amount_mismatch_weight
                signals.append(
                    FraudSignalDetail(
                        signal_id="SIG_MODERATE_AMOUNT_MISMATCH",
                        description=issue.description,
                        evidence_ids=issue.evidence_ids,
                        severity="medium",
                        weight=weight,
                        contribution=round(weight * exposure_factor, 4),
                    )
                )
            elif issue.issue_id == "CONS-POLICY-PERIOD":
                weight = FRAUD_SCORING.policy_period_conflict_weight
                signals.append(
                    FraudSignalDetail(
                        signal_id="SIG_POLICY_PERIOD_CONFLICT",
                        description=issue.description,
                        evidence_ids=issue.evidence_ids,
                        severity="high",
                        weight=weight,
                        contribution=round(weight * exposure_factor, 4),
                    )
                )
            elif issue.issue_id in {
                "CONS-ZONE-MISMATCH",
                "CONS-SEVERITY-MISMATCH",
                "CONS-FORM-ESTIMATE-ZONE-MISMATCH",
            }:
                weight = FRAUD_SCORING.damage_image_contradiction_weight
                signals.append(
                    FraudSignalDetail(
                        signal_id="SIG_DAMAGE_IMAGE_CONTRADICTION",
                        description=issue.description,
                        evidence_ids=issue.evidence_ids,
                        severity="medium",
                        weight=weight,
                        contribution=round(weight * exposure_factor, 4),
                    )
                )

        # Contextual signals: overnight high-value claim & recent policy high-value claim
        declared_amt = (
            float(decl_amt_ev.attributes.get("declared_amount_eur", 0.0))
            if decl_amt_ev
            else float(est_amt_ev.attributes.get("amount_eur", 0.0))
            if est_amt_ev
            else 0.0
        )

        if (
            inc_type_ev
            and inc_type_ev.attributes.get("overnight_flag")
            and declared_amt >= FRAUD_SCORING.high_claim_amount_eur
        ):
            weight = FRAUD_SCORING.overnight_high_claim_weight
            ev_ids = [inc_type_ev.evidence_id]
            if decl_amt_ev:
                ev_ids.append(decl_amt_ev.evidence_id)
            signals.append(
                FraudSignalDetail(
                    signal_id="SIG_UNVERIFIED_OVERNIGHT_HIGH_CLAIM",
                    description=(
                        f"Sinistre nocturne declare sans tiers identifie avec montant eleve "
                        f"({declared_amt:.0f} EUR)."
                    ),
                    evidence_ids=ev_ids,
                    severity="low",
                    weight=weight,
                    contribution=round(weight * exposure_factor, 4),
                )
            )

        policy_ev = next(
            (
                ev
                for ev in store.evidences
                if ev.source_type == "contract" and "policy_id" in ev.attributes
            ),
            None,
        )
        if policy_ev and inc_date_ev and declared_amt >= FRAUD_SCORING.high_claim_amount_eur:
            eff_from_raw = policy_ev.attributes.get("effective_from")
            inc_raw = inc_date_ev.attributes.get("incident_date")
            if isinstance(eff_from_raw, str) and isinstance(inc_raw, str):
                try:
                    days_since_start = (
                        date.fromisoformat(inc_raw) - date.fromisoformat(eff_from_raw)
                    ).days
                    if 0 <= days_since_start <= FRAUD_SCORING.recent_policy_days_threshold:
                        weight = FRAUD_SCORING.recent_policy_high_claim_weight
                        signals.append(
                            FraudSignalDetail(
                                signal_id="SIG_RECENT_POLICY_HIGH_CLAIM",
                                description=(
                                    f"Sinistre de montant eleve ({declared_amt:.0f} EUR) survenu "
                                    f"{days_since_start} jours apres le debut de la police."
                                ),
                                evidence_ids=[policy_ev.evidence_id, inc_date_ev.evidence_id],
                                severity="low",
                                weight=weight,
                                contribution=round(weight * exposure_factor, 4),
                            )
                        )
                except ValueError:
                    pass

        raw_score = FRAUD_SCORING.baseline_score + sum(sig.contribution for sig in signals)
        final_score = round(min(1.0, max(0.0, raw_score)), 4)

        if final_score >= FRAUD_SCORING.medium_risk_max:
            risk_level: FraudRiskLevel = "high"
        elif final_score >= FRAUD_SCORING.low_risk_max:
            risk_level = "medium"
        else:
            risk_level = "low"

        summary_signals = [f"{sig.signal_id}: {sig.description}" for sig in signals]
        if policy_analysis.is_excluded and signals:
            summary_signals.append(
                "Note : sinistre exclu (C-02, exposition 0 EUR) — ponderation reduite appliquee."
            )
        elif not summary_signals:
            summary_signals.append(
                "Aucune incoherence temporelle, financiere ou visuelle detectee."
            )

        return FraudAssessment(
            score=final_score,
            risk_level=risk_level,
            signals=signals,
            summary_signals=summary_signals,
        )
