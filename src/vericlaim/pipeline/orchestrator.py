"""Deterministic code-driven orchestration pipeline for VeriClaim."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from vericlaim.analysis import (
    ConsistencyAuditor,
    FraudRiskEngine,
    PolicyAnalyzer,
    load_contract_clauses,
)
from vericlaim.config import (
    ESTIMATED_LLM_COST_PER_CLAIM_USD,
    ESTIMATED_LOCAL_COST_USD,
    Settings,
)
from vericlaim.decision import BlindArbiter, generate_settlement_letter, validate_decision_citations
from vericlaim.evidence_store import (
    EvidenceStoreBuilder,
    EvidenceStoreValidationError,
    EvidenceStoreValidator,
)
from vericlaim.extractors import (
    extract_document_evidences,
    extract_form_evidences,
    extract_image_evidences,
)
from vericlaim.extractors.form_extractor import infer_incident_type
from vericlaim.ingestion import load_policies_catalog, validate_claim_input
from vericlaim.logging_utils import configure_logging
from vericlaim.providers import (
    GeminiMultimodalProvider,
    LLMProvider,
    OpenAICompatibleProvider,
    VisionProvider,
    build_llm_provider,
    build_vision_provider,
)
from vericlaim.schemas import (
    ClaimInput,
    ClaimProcessingReport,
    ConsistencySummary,
    FraudSummary,
    PipelineErrorCode,
    PolicyRecord,
    ProcessingTelemetry,
    StageMetric,
)


class VeriClaimOrchestrator:
    """Deterministic Python orchestrator coordinating all claim-processing stages."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_provider: LLMProvider | None = None,
        vision_provider: VisionProvider | None = None,
    ) -> None:
        self.settings = settings or Settings()
        configure_logging(self.settings.log_level)
        self.logger = logging.getLogger("vericlaim.orchestrator")

        self.llm_provider = llm_provider or build_llm_provider(self.settings)
        self.vision_provider = vision_provider or build_vision_provider(
            self.settings, self.llm_provider
        )

        clauses = load_contract_clauses(self.settings.contract_path)
        policies = load_policies_catalog(self.settings.synthetic_dir / "policies.json")
        self.policy_analyzer = PolicyAnalyzer(clauses=clauses, policies=policies)
        self.consistency_auditor = ConsistencyAuditor()
        self.fraud_engine = FraudRiskEngine()
        self.store_validator = EvidenceStoreValidator(self.settings.schema_path)
        self.arbiter = BlindArbiter(valid_clause_ids=self.policy_analyzer.valid_clause_ids)

    def process_claim(
        self,
        claim: ClaimInput,
        base_dir: Path,
        allowed_roots: tuple[Path, ...] | None = None,
    ) -> ClaimProcessingReport:
        """Execute the full deterministic VeriClaim pipeline on a single claim."""
        total_start = time.perf_counter()
        stage_metrics: list[StageMetric] = []
        error_codes: list[PipelineErrorCode] = []

        # Stage 1: Input validation & security checks
        t0 = time.perf_counter()
        validation = validate_claim_input(
            claim=claim,
            base_dir=base_dir,
            settings=self.settings,
            allowed_roots=allowed_roots,
        )
        for code in validation.error_codes:
            if code not in error_codes:
                error_codes.append(code)
        stage_metrics.append(
            StageMetric(
                stage="input_validation_and_classification",
                duration_ms=round((time.perf_counter() - t0) * 1000, 3),
                status="ok" if validation.is_valid else "error",
                detail="; ".join(validation.messages) if validation.messages else None,
            )
        )

        # Stage 2: Multimodal extraction into EvidenceStoreBuilder
        t0 = time.perf_counter()
        builder = EvidenceStoreBuilder(claim_id=claim.claim_id)
        if "invalid_input" not in error_codes or claim.domain.strip().lower() == "auto":
            builder.extend(extract_form_evidences(claim))

        for att in validation.validated_attachments:
            if att.modality in {"image_svg", "image_raster"}:
                img_out = extract_image_evidences(att, vision_provider=self.vision_provider)
                builder.extend(img_out.evidences)
                for code in img_out.error_codes:
                    if code not in error_codes:
                        error_codes.append(code)
            elif att.modality in {"document_pdf", "document_text"}:
                doc_out = extract_document_evidences(att, llm_provider=self.llm_provider)
                builder.extend(doc_out.evidences)
                for code in doc_out.error_codes:
                    if code not in error_codes:
                        error_codes.append(code)
            else:
                if att.error_code and att.error_code not in error_codes:
                    error_codes.append(att.error_code)

        stage_metrics.append(
            StageMetric(
                stage="multimodal_extraction",
                duration_ms=round((time.perf_counter() - t0) * 1000, 3),
                status="warning" if error_codes else "ok",
                detail=f"{len(builder._items)} preuve(s) extraite(s)",
            )
        )

        # Stage 3: Policy resolution & evidence registration into EvidenceStore
        t0 = time.perf_counter()
        inline_policy: PolicyRecord | None = None
        if claim.policy is not None:
            inline_policy = PolicyRecord(
                policy_id=claim.policy.policy_id,
                product="inline-policy",
                effective_from=claim.policy.effective_from,
                effective_to=claim.policy.effective_to,
                coverage=[claim.policy.coverage],
                deductible_eur=claim.policy.deductible_eur,
            )
        policy_record = self.policy_analyzer.resolve_policy(
            claim.resolved_policy_id, inline_policy=inline_policy
        )
        incident_type = infer_incident_type(claim)
        self.policy_analyzer.register_policy_evidence(
            builder=builder,
            policy=policy_record,
            incident_type=incident_type,
            missing_evidence_reasons=[],
        )
        prelim_policy = self.policy_analyzer.analyze(builder.build())
        if prelim_policy.missing_evidence_reasons and "ev-contract-c-03" not in builder._seen_ids:
            self.policy_analyzer.register_policy_evidence(
                builder=builder,
                policy=policy_record,
                incident_type=incident_type,
                missing_evidence_reasons=prelim_policy.missing_evidence_reasons,
            )

        # Stage 4: EvidenceStore-only policy, consistency, and fraud analysis
        store_for_analysis = builder.build()
        policy_analysis = self.policy_analyzer.analyze(store_for_analysis)
        consistency_report = self.consistency_auditor.audit(store_for_analysis, policy_analysis)
        fraud_assessment = self.fraud_engine.evaluate(
            store_for_analysis, policy_analysis, consistency_report
        )

        evidence_store = builder.build(
            fraud=FraudSummary(
                score=fraud_assessment.score,
                signals=fraud_assessment.summary_signals,
            ),
            consistency=ConsistencySummary(
                status=consistency_report.status,
                issues=consistency_report.summary_issues,
            ),
        )

        store_valid = True
        try:
            self.store_validator.validate(evidence_store)
        except EvidenceStoreValidationError as exc:
            store_valid = False
            self.logger.error("Validation EvidenceStore echouee: %s", exc)
            if "extraction_failed" not in error_codes:
                error_codes.append("extraction_failed")

        stage_metrics.append(
            StageMetric(
                stage="policy_consistency_and_fraud_analysis",
                duration_ms=round((time.perf_counter() - t0) * 1000, 3),
                status="ok" if store_valid else "error",
                detail=f"fraud={fraud_assessment.score:.2f} ({fraud_assessment.risk_level})",
            )
        )

        # Stage 5: Blind arbitration (consumes ONLY EvidenceStore & structured analysis)
        t0 = time.perf_counter()
        decision = self.arbiter.decide(
            evidence_store=evidence_store,
            policy_analysis=policy_analysis,
            fraud_assessment=fraud_assessment,
            consistency=consistency_report,
            extraction_errors=error_codes,
        )
        cit_check = validate_decision_citations(
            decision, evidence_store, self.policy_analyzer.valid_clause_ids
        )
        stage_metrics.append(
            StageMetric(
                stage="blind_arbitration_and_citation_validation",
                duration_ms=round((time.perf_counter() - t0) * 1000, 3),
                status="ok" if cit_check.is_valid else "error",
                detail=f"decision={decision.decision}, route={decision.route}",
            )
        )

        # Stage 6: Draft policyholder letter
        t0 = time.perf_counter()
        letter = generate_settlement_letter(decision, policy_analysis, self.llm_provider)
        stage_metrics.append(
            StageMetric(
                stage="letter_generation",
                duration_ms=round((time.perf_counter() - t0) * 1000, 3),
                status="ok",
            )
        )

        total_ms = round((time.perf_counter() - total_start) * 1000, 3)
        uses_remote = (
            isinstance(self.llm_provider, (OpenAICompatibleProvider, GeminiMultimodalProvider))
            and self.llm_provider.is_available()
        )
        schema_retries = (
            self.llm_provider.schema_retries
            if isinstance(self.llm_provider, (OpenAICompatibleProvider, GeminiMultimodalProvider))
            else 0
        )

        telemetry = ProcessingTelemetry(
            total_duration_ms=total_ms,
            stage_metrics=stage_metrics,
            provider_mode=f"{self.llm_provider.name} | vision:{self.vision_provider.name}",
            estimated_cost_usd=ESTIMATED_LLM_COST_PER_CLAIM_USD
            if uses_remote
            else ESTIMATED_LOCAL_COST_USD,
            schema_retries=schema_retries,
            evidence_store_valid=store_valid,
            citations_valid=cit_check.is_valid,
        )

        return ClaimProcessingReport(
            claim_id=claim.claim_id,
            validated_attachments=validation.validated_attachments,
            evidence_store=evidence_store,
            policy_analysis=policy_analysis,
            consistency_report=consistency_report,
            fraud_assessment=fraud_assessment,
            decision=decision,
            settlement_letter=letter,
            telemetry=telemetry,
        )
