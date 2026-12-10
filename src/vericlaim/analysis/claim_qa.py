"""Grounded conversational Q&A agent strictly limited to EvidenceStore & decision artifacts."""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel, Field

from vericlaim.providers.base import (
    LLMProvider,
    ProviderOutputValidationError,
    ProviderUnavailableError,
)
from vericlaim.schemas import ClaimProcessingReport

logger = logging.getLogger("vericlaim.analysis.claim_qa")


class ClaimQAResponse(BaseModel):
    """Structured answer strictly grounded in verified EvidenceStore & policy citations."""

    answer: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)
    provider_used: str = "local_grounded"


class _LLMQAPayload(BaseModel):
    answer: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)


class ClaimQAAgent:
    """Answers natural-language adjuster questions strictly from EvidenceStore (never raw files)."""

    def _valid_ids(self, report: ClaimProcessingReport) -> set[str]:
        ev_ids = {ev.evidence_id for ev in report.evidence_store.evidences}
        clause_ids = {c.clause_id for c in report.policy_analysis.matched_clauses}
        clause_ids.update(report.decision.policy_citations)
        return ev_ids | clause_ids

    def _filter_citations(
        self,
        raw_citations: list[str],
        valid_ids: set[str],
        fallback: list[str],
    ) -> list[str]:
        cleaned: list[str] = []
        for item in raw_citations:
            cid = str(item).strip()
            if cid in valid_ids and cid not in cleaned:
                cleaned.append(cid)
        return cleaned or [c for c in fallback if c in valid_ids][:4]

    def _build_grounded_context(self, report: ClaimProcessingReport) -> dict[str, Any]:
        """Build a strict EvidenceStore-only JSON context (zero raw file paths or binary data)."""
        dec = report.decision
        pa = report.policy_analysis
        fa = report.fraud_assessment
        cr = report.consistency_report
        return {
            "claim_id": report.claim_id,
            "decision": {
                "decision": dec.decision,
                "route": dec.route,
                "eligible_amount_eur": dec.eligible_amount_eur,
                "fraud_score": dec.fraud_score,
                "fraud_risk": dec.fraud_risk,
                "confidence": dec.confidence,
                "explanation": dec.explanation,
                "citations": dec.citations,
                "error_states": dec.error_states,
            },
            "policy": {
                "policy_id": pa.policy_id,
                "is_covered": pa.is_covered,
                "is_excluded": pa.is_excluded,
                "deductible_eur": pa.deductible_eur,
                "repair_estimate_eur": pa.repair_estimate_eur,
                "missing_reasons": pa.missing_evidence_reasons,
                "clauses": [
                    {"clause_id": c.clause_id, "title": c.title, "text": c.text}
                    for c in pa.matched_clauses
                ],
            },
            "fraud_signals": [
                {
                    "signal_id": s.signal_id,
                    "severity": s.severity,
                    "weight": s.weight,
                    "description": s.description,
                    "evidence_ids": s.evidence_ids,
                }
                for s in fa.signals
            ],
            "consistency": {
                "status": cr.status,
                "issues": [
                    {
                        "issue_id": i.issue_id,
                        "severity": i.severity,
                        "description": i.description,
                        "evidence_ids": i.evidence_ids,
                    }
                    for i in cr.issues
                ],
            },
            "evidences": [
                {
                    "evidence_id": ev.evidence_id,
                    "source_type": ev.source_type,
                    "claim": ev.claim,
                    "confidence": ev.confidence,
                }
                for ev in report.evidence_store.evidences
            ],
        }

    def _deterministic_answer(
        self,
        question: str,
        report: ClaimProcessingReport,
        valid_ids: set[str],
    ) -> ClaimQAResponse:
        q = question.lower()
        dec = report.decision
        pa = report.policy_analysis
        fa = report.fraud_assessment
        cr = report.consistency_report

        # 1. Fraud / vigilance signals
        if any(k in q for k in ("fraude", "fraud", "risque", "signal", "suspect", "alerte")):
            if fa.signals:
                sig_lines = "; ".join(f"{s.signal_id} ({s.description})" for s in fa.signals[:4])
                cites = [eid for s in fa.signals for eid in s.evidence_ids] + dec.policy_citations
                return ClaimQAResponse(
                    answer=(
                        f"L'indice de vigilance fraude est de {dec.fraud_score:.2f} "
                        f"({dec.fraud_risk}) sur la base de {len(fa.signals)} signal(aux) : "
                        f"{sig_lines}. Ce score justifie une vérification humaine et ne constitue "
                        "pas une preuve de fraude."
                    ),
                    citations=self._filter_citations(cites, valid_ids, dec.citations),
                    provider_used="local_grounded",
                )
            return ClaimQAResponse(
                answer=(
                    f"Aucun signal d'alerte matérielle n'a été déclenché sur {report.claim_id} "
                    f"(score de vigilance : {dec.fraud_score:.2f}, niveau {dec.fraud_risk})."
                ),
                citations=self._filter_citations(dec.citations, valid_ids, dec.citations),
                provider_used="local_grounded",
            )

        # 2. Payout / deductible / amount
        if any(
            k in q for k in ("montant", "indemn", "franchise", "calcul", "devis", "euro", "pay")
        ):
            if dec.eligible_amount_eur is not None and dec.decision == "covered":
                return ClaimQAResponse(
                    answer=(
                        f"Le montant éligible est de {dec.eligible_amount_eur:.0f} EUR, calculé "
                        f"à partir du devis retenu ({pa.repair_estimate_eur or 0:.0f} EUR) moins "
                        f"la franchise contractuelle ({pa.deductible_eur or 0:.0f} EUR)."
                    ),
                    citations=self._filter_citations(
                        ["ev-pdf-estimate-amount", "C-01", "C-05", *dec.citations],
                        valid_ids,
                        dec.citations,
                    ),
                    provider_used="local_grounded",
                )
            if dec.decision == "not_covered":
                return ClaimQAResponse(
                    answer=(
                        "Le montant indemnisable est de 0 EUR car le sinistre relève d'une "
                        f"exclusion contractuelle ({', '.join(dec.policy_citations) or 'C-02'})."
                    ),
                    citations=self._filter_citations(dec.citations, valid_ids, dec.citations),
                    provider_used="local_grounded",
                )
            return ClaimQAResponse(
                answer=(
                    "Aucun montant n'est encore versé : le dossier est suspendu en revue "
                    f"({dec.route}). {dec.explanation}"
                ),
                citations=self._filter_citations(dec.citations, valid_ids, dec.citations),
                provider_used="local_grounded",
            )

        # 3. Missing documents / attachments / errors
        if any(k in q for k in ("manqu", "piece", "pièce", "doc", "justificatif", "missing")):
            if pa.missing_evidence_reasons:
                return ClaimQAResponse(
                    answer=(
                        "Pièces justificatives manquantes détectées : "
                        + " ".join(pa.missing_evidence_reasons)
                    ),
                    citations=self._filter_citations(
                        ["C-03", *dec.citations], valid_ids, dec.citations
                    ),
                    provider_used="local_grounded",
                )
            invalid_atts = [a for a in report.validated_attachments if not a.is_valid]
            if invalid_atts:
                names = ", ".join(f"{a.original_path} ({a.error_code})" for a in invalid_atts)
                return ClaimQAResponse(
                    answer=f"Des pièces jointes ont été rejetées lors de la validation : {names}.",
                    citations=self._filter_citations(dec.citations, valid_ids, dec.citations),
                    provider_used="local_grounded",
                )
            return ClaimQAResponse(
                answer=(
                    f"Toutes les pièces requises sont présentes et valides "
                    f"({len(report.validated_attachments)} pièce(s) vérifiée(s), "
                    f"{len(report.evidence_store.evidences)} preuves dans l'EvidenceStore)."
                ),
                citations=self._filter_citations(dec.citations, valid_ids, dec.citations),
                provider_used="local_grounded",
            )

        # 4. Policy / clauses
        if any(k in q for k in ("clause", "contrat", "police", "garantie", "exclu")):
            clauses_txt = ", ".join(
                f"{c.clause_id} ({c.title})"
                for c in pa.matched_clauses
                if c.clause_id in set(dec.policy_citations)
            )
            cited_clauses = clauses_txt or ", ".join(dec.policy_citations)
            return ClaimQAResponse(
                answer=(
                    f"Police analysée : {pa.policy_id or 'non trouvée'}. "
                    f"Clauses applicables citées : {cited_clauses}. {pa.rationale}"
                ),
                citations=self._filter_citations(
                    [*dec.policy_citations, *dec.evidence_citations[:3]],
                    valid_ids,
                    dec.citations,
                ),
                provider_used="local_grounded",
            )

        # 5. Consistency / contradictions
        if any(k in q for k in ("coheren", "cohéren", "contradi", "ecart", "écart", "zone")):
            if cr.issues:
                details = "; ".join(i.description for i in cr.issues[:3])
                return ClaimQAResponse(
                    answer=f"Statut de cohérence : {cr.status}. Anomalies relevées : {details}",
                    citations=self._filter_citations(dec.citations, valid_ids, dec.citations),
                    provider_used="local_grounded",
                )
            return ClaimQAResponse(
                answer=(
                    "Aucune incohérence n'a été détectée entre le formulaire, les photos, "
                    "le devis et la police (statut : consistent)."
                ),
                citations=self._filter_citations(dec.citations, valid_ids, dec.citations),
                provider_used="local_grounded",
            )

        # Default: executive explanation of the decision
        return ClaimQAResponse(
            answer=(
                f"Dossier {report.claim_id} — Décision : {dec.decision} (routage : {dec.route}, "
                f"confiance : {dec.confidence:.0%}, vigilance fraude : {dec.fraud_score:.2f}). "
                f"{dec.explanation}"
            ),
            citations=self._filter_citations(dec.citations, valid_ids, dec.citations),
            provider_used="local_grounded",
        )

    def ask(
        self,
        report: ClaimProcessingReport,
        question: str,
        llm_provider: LLMProvider | None = None,
    ) -> ClaimQAResponse:
        """Answer a natural-language question strictly grounded in EvidenceStore."""
        clean_q = question.strip()
        if not clean_q:
            raise ValueError("La question ne peut pas être vide.")

        valid_ids = self._valid_ids(report)

        if (
            llm_provider is not None
            and llm_provider.name != "local_deterministic"
            and llm_provider.is_available()
        ):
            context = self._build_grounded_context(report)
            system_prompt = (
                "Tu es l'assistant gestionnaire sinistres AXA VeriClaim. "
                "Réponds de façon claire, concise et professionnelle en français (2 à 4 phrases) "
                "en te basant UNIQUEMENT sur le contexte EvidenceStore fourni. "
                "N'invente aucun chiffre ni identifiant et n'accuse jamais l'assuré de fraude. "
                'Retourne STRICTEMENT un JSON : {"answer": "...", '
                '"citations": ["ev-...", "C-..."]} '
                "en n'utilisant que des identifiants présents dans le contexte."
            )
            user_prompt = json.dumps(
                {"question": clean_q, "grounded_context": context},
                ensure_ascii=False,
            )
            try:
                llm_res = llm_provider.generate_structured(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_model=_LLMQAPayload,
                )
                verified_cites = self._filter_citations(
                    llm_res.citations,
                    valid_ids,
                    report.decision.citations,
                )
                return ClaimQAResponse(
                    answer=llm_res.answer.strip(),
                    citations=verified_cites,
                    provider_used=llm_provider.name,
                )
            except (
                ProviderUnavailableError,
                ProviderOutputValidationError,
                NotImplementedError,
            ) as exc:
                logger.warning("Repli déterministe pour l'assistant Q&A: %s", exc)

        return self._deterministic_answer(clean_q, report, valid_ids)
