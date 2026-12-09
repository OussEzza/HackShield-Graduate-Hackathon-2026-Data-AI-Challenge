"""Cross-modal and temporal consistency auditor (EvidenceStore-only)."""

from __future__ import annotations

from datetime import date

from vericlaim.config import FRAUD_SCORING
from vericlaim.schemas import (
    ConsistencyIssue,
    ConsistencyReport,
    ConsistencyStatus,
    EvidenceItem,
    EvidenceStore,
    PolicyAnalysisResult,
)


class ConsistencyAuditor:
    """Audits temporal, financial, and spatial coherence strictly from EvidenceStore."""

    def audit(
        self,
        store: EvidenceStore,
        policy_analysis: PolicyAnalysisResult,
    ) -> ConsistencyReport:
        issues: list[ConsistencyIssue] = []

        inc_date_ev = store.get_evidence("ev-form-incident-date")
        inc_type_ev = store.get_evidence("ev-form-incident-type")
        decl_amt_ev = store.get_evidence("ev-form-declared-amount")
        est_amt_ev = store.get_evidence("ev-pdf-estimate-amount")
        est_date_ev = store.get_evidence("ev-pdf-estimate-date")
        est_zone_ev = store.get_evidence("ev-pdf-estimate-zone")
        image_evs: list[EvidenceItem] = [ev for ev in store.evidences if ev.source_type == "image"]

        incident_date: date | None = None
        if inc_date_ev:
            raw_d = inc_date_ev.attributes.get("incident_date")
            if isinstance(raw_d, str):
                try:
                    incident_date = date.fromisoformat(raw_d)
                except ValueError:
                    issues.append(
                        ConsistencyIssue(
                            issue_id="CONS-INVALID-INCIDENT-DATE",
                            severity="contradiction",
                            description=f"Date d'incident invalide: {raw_d}.",
                            evidence_ids=[inc_date_ev.evidence_id],
                        )
                    )

        # 1. Policy validity date check
        if policy_analysis.policy_active_on_incident_date is False and inc_date_ev:
            issues.append(
                ConsistencyIssue(
                    issue_id="CONS-POLICY-PERIOD",
                    severity="contradiction",
                    description="Date du sinistre en dehors de la periode de validite du contrat.",
                    evidence_ids=[inc_date_ev.evidence_id],
                )
            )

        # 2. Estimate date vs incident date
        if incident_date and est_date_ev and inc_date_ev:
            raw_est_d = est_date_ev.attributes.get("estimate_date")
            if isinstance(raw_est_d, str):
                try:
                    est_date = date.fromisoformat(raw_est_d)
                    if est_date < incident_date:
                        delta_days = (incident_date - est_date).days
                        issues.append(
                            ConsistencyIssue(
                                issue_id="CONS-BACKDATED-ESTIMATE",
                                severity="contradiction",
                                description=(
                                    f"Devis date du {est_date} soit {delta_days} jour(s) avant "
                                    f"le sinistre declare ({incident_date})."
                                ),
                                evidence_ids=[est_date_ev.evidence_id, inc_date_ev.evidence_id],
                            )
                        )
                except ValueError:
                    pass

        # 3. Declared amount vs repair estimate amount
        if decl_amt_ev and est_amt_ev:
            decl_val = float(decl_amt_ev.attributes.get("declared_amount_eur", 0.0))
            est_val = float(est_amt_ev.attributes.get("amount_eur", 0.0))
            if est_val > 0:
                ratio = decl_val / est_val
                rel_diff = abs(decl_val - est_val) / est_val
                if ratio >= FRAUD_SCORING.severe_amount_ratio_threshold:
                    issues.append(
                        ConsistencyIssue(
                            issue_id="CONS-AMOUNT-SEVERE-MISMATCH",
                            severity="contradiction",
                            description=(
                                f"Ecart financier majeur : montant declare ({decl_val:.0f} EUR) "
                                f"= {ratio:.2f}x le devis ({est_val:.0f} EUR)."
                            ),
                            evidence_ids=[decl_amt_ev.evidence_id, est_amt_ev.evidence_id],
                        )
                    )
                elif rel_diff > FRAUD_SCORING.moderate_amount_diff_ratio_threshold:
                    issues.append(
                        ConsistencyIssue(
                            issue_id="CONS-AMOUNT-MODERATE-MISMATCH",
                            severity="warning",
                            description=(
                                f"Ecart de montant entre declaration ({decl_val:.0f} EUR) "
                                f"et devis ({est_val:.0f} EUR)."
                            ),
                            evidence_ids=[decl_amt_ev.evidence_id, est_amt_ev.evidence_id],
                        )
                    )

        # 4. Declared damage zone & severity vs visual evidence
        if inc_type_ev and image_evs:
            decl_zone = str(inc_type_ev.attributes.get("declared_zone", "unspecified"))
            decl_sev = str(inc_type_ev.attributes.get("declared_severity", "unspecified"))

            damaged_imgs = [
                ev for ev in image_evs if ev.attributes.get("severity", "none") != "none"
            ]
            damaged_zones = {
                str(ev.attributes.get("zone_code", "unspecified")) for ev in damaged_imgs
            }

            if decl_zone != "unspecified" and not damaged_imgs:
                issues.append(
                    ConsistencyIssue(
                        issue_id="CONS-NO-VISIBLE-DAMAGE",
                        severity="warning",
                        description=(
                            f"Dommage declare sur la zone '{decl_zone}', mais aucune image "
                            "ne montre de dommage notable."
                        ),
                        evidence_ids=[inc_type_ev.evidence_id, *[e.evidence_id for e in image_evs]],
                    )
                )
            elif (
                decl_zone != "unspecified"
                and damaged_zones
                and "unspecified" not in damaged_zones
                and decl_zone not in damaged_zones
            ):
                issues.append(
                    ConsistencyIssue(
                        issue_id="CONS-ZONE-MISMATCH",
                        severity="contradiction",
                        description=(
                            f"Incoherence de zone : declaration '{decl_zone}' vs "
                            f"images {sorted(damaged_zones)}."
                        ),
                        evidence_ids=[
                            inc_type_ev.evidence_id,
                            *[e.evidence_id for e in damaged_imgs],
                        ],
                    )
                )

            if decl_sev == "major" and damaged_imgs:
                img_sevs = {str(e.attributes.get("severity")) for e in damaged_imgs}
                if "major" not in img_sevs and "severe" not in img_sevs:
                    issues.append(
                        ConsistencyIssue(
                            issue_id="CONS-SEVERITY-MISMATCH",
                            severity="contradiction",
                            description=(
                                f"Gravite declaree 'major' non corroboree par les images "
                                f"(severite observee: {sorted(img_sevs)})."
                            ),
                            evidence_ids=[
                                inc_type_ev.evidence_id,
                                *[e.evidence_id for e in damaged_imgs],
                            ],
                        )
                    )

        # 5. Zone coherence between declared form and repair estimate
        if inc_type_ev and est_zone_ev:
            decl_zone = str(inc_type_ev.attributes.get("declared_zone", "unspecified"))
            est_zone = str(est_zone_ev.attributes.get("zone_code", "unspecified"))
            if decl_zone != "unspecified" and est_zone != "unspecified" and decl_zone != est_zone:
                issues.append(
                    ConsistencyIssue(
                        issue_id="CONS-FORM-ESTIMATE-ZONE-MISMATCH",
                        severity="contradiction",
                        description=(
                            f"Zone declaree ({decl_zone}) differente de la zone du devis "
                            f"({est_zone})."
                        ),
                        evidence_ids=[inc_type_ev.evidence_id, est_zone_ev.evidence_id],
                    )
                )

        # 6. Missing required evidence (ambiguity, not contradiction)
        if policy_analysis.missing_required_evidence:
            issues.append(
                ConsistencyIssue(
                    issue_id="CONS-MISSING-EVIDENCE",
                    severity="warning",
                    description=(
                        "Pieces justificatives incompletes : "
                        + "; ".join(policy_analysis.missing_evidence_reasons)
                    ),
                    evidence_ids=[inc_type_ev.evidence_id] if inc_type_ev else [],
                )
            )

        has_contradiction = any(i.severity == "contradiction" for i in issues)
        has_warning = any(i.severity == "warning" for i in issues)

        if has_contradiction and not policy_analysis.is_excluded:
            status: ConsistencyStatus = "inconsistent"
        elif has_contradiction and policy_analysis.is_excluded:
            # Excluded peril (0 EUR exposure) with generic attached document notes ambiguity
            status = "ambiguous"
        elif has_warning:
            status = "ambiguous"
        else:
            status = "consistent"

        summary_issues = [i.description for i in issues]
        return ConsistencyReport(
            status=status,
            issues=issues,
            summary_issues=summary_issues,
        )
