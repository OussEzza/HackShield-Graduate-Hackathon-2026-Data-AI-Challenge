"""Strict Pydantic v2 schemas aligned with contracts/evidence-store.schema.json."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

PipelineErrorCode = Literal[
    "invalid_input",
    "low_quality",
    "extraction_failed",
    "citation_invalid",
    "needs_human_review",
]

SourceType = Literal["form", "image", "pdf", "audio", "contract"]
ConsistencyStatus = Literal["consistent", "ambiguous", "inconsistent"]
CoverageDecision = Literal["covered", "not_covered", "undetermined"]
FinalDecision = Literal["covered", "not_covered", "human_review"]
RouteType = Literal["automatic", "human_review", "fraud_review"]
FraudRiskLevel = Literal["low", "medium", "high", "unknown"]


class AttachmentSpec(BaseModel):
    """Normalized attachment reference inside a claim dossier."""

    type: Literal["image", "pdf", "text", "audio", "unknown"] = "unknown"
    path: str


class IncidentInput(BaseModel):
    """Incident details from either sample-claim or synthetic-dataset format."""

    date: str
    type: str | None = None
    location: str | None = None
    description: str
    estimated_amount_eur: float | None = Field(default=None, ge=0)


class InlinePolicyInput(BaseModel):
    """Optional inline policy details (used in data/sample-claim/claim.json)."""

    policy_id: str
    coverage: str
    deductible_eur: float = Field(ge=0)
    effective_from: str | None = None
    effective_to: str | None = None


class ClaimInput(BaseModel):
    """Normalized incoming automobile insurance claim."""

    model_config = ConfigDict(extra="allow")

    claim_id: str = Field(min_length=1)
    domain: str = "auto"
    declared_at: str | None = None
    policy_id: str | None = None
    policy: InlinePolicyInput | None = None
    incident: IncidentInput
    estimated_amount_eur: float | None = Field(default=None, ge=0)
    attachments: list[AttachmentSpec | str] = Field(default_factory=list)
    reported_by: str | None = None

    @property
    def resolved_policy_id(self) -> str | None:
        if self.policy_id:
            return self.policy_id
        if self.policy:
            return self.policy.policy_id
        return None

    @property
    def resolved_estimated_amount_eur(self) -> float | None:
        if self.estimated_amount_eur is not None:
            return float(self.estimated_amount_eur)
        if self.incident.estimated_amount_eur is not None:
            return float(self.incident.estimated_amount_eur)
        return None

    def normalized_attachments(self) -> list[AttachmentSpec]:
        """Return attachments in uniform AttachmentSpec form."""
        items: list[AttachmentSpec] = []
        for entry in self.attachments:
            if isinstance(entry, AttachmentSpec):
                items.append(entry)
            else:
                lower = entry.lower()
                if lower.endswith((".svg", ".png", ".jpg", ".jpeg", ".webp")):
                    kind: Literal["image", "pdf", "text", "audio", "unknown"] = "image"
                elif lower.endswith(".pdf"):
                    kind = "pdf"
                elif lower.endswith(".txt"):
                    kind = "text"
                else:
                    kind = "unknown"
                items.append(AttachmentSpec(type=kind, path=entry))
        return items


class EvidenceItem(BaseModel):
    """Single traceable evidence entry conforming to contracts/evidence-store.schema.json."""

    evidence_id: str = Field(pattern=r"^ev-[a-z0-9-]+$")
    source_type: SourceType
    source_ref: str = Field(min_length=1)
    claim: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    attributes: dict[str, Any] = Field(default_factory=dict)

    @field_validator("confidence")
    @classmethod
    def _round_confidence(cls, value: float) -> float:
        return round(float(value), 4)


class FraudSummary(BaseModel):
    """Contract-level fraud section inside EvidenceStore."""

    score: float = Field(ge=0.0, le=1.0)
    signals: list[str] = Field(default_factory=list)


class ConsistencySummary(BaseModel):
    """Contract-level consistency section inside EvidenceStore."""

    status: ConsistencyStatus
    issues: list[str] = Field(default_factory=list)


class EvidenceStore(BaseModel):
    """Typed boundary object shared between specialist extractors and the BlindArbiter."""

    claim_id: str
    domain: Literal["auto"] = "auto"
    evidences: list[EvidenceItem] = Field(default_factory=list)
    fraud: FraudSummary = Field(default_factory=lambda: FraudSummary(score=0.0, signals=[]))
    consistency: ConsistencySummary = Field(
        default_factory=lambda: ConsistencySummary(status="consistent", issues=[])
    )

    def get_evidence(self, evidence_id: str) -> EvidenceItem | None:
        for item in self.evidences:
            if item.evidence_id == evidence_id:
                return item
        return None

    def evidence_ids(self) -> set[str]:
        return {item.evidence_id for item in self.evidences}

    def to_contract_dict(self) -> dict[str, Any]:
        """Serialize strictly to the JSON structure required by evidence-store.schema.json."""
        return self.model_dump(mode="json")


class PolicyClause(BaseModel):
    """Parsed clause from the synthetic insurance policy corpus."""

    clause_id: str = Field(pattern=r"^C-\d{2}$")
    title: str
    text: str
    relevance_score: float = 0.0
    bm25_score: float = 0.0
    tfidf_score: float = 0.0
    rrf_score: float = 0.0


class VisionDamageFinding(BaseModel):
    """Strict Pydantic schema for multimodal Vision AI image analysis."""

    zone: str = Field(min_length=1)
    zone_code: Literal["front", "rear", "left_side", "unspecified"] = "unspecified"
    damage_types: list[str] = Field(default_factory=list)
    severity: Literal["none", "minor", "moderate", "major"] = "minor"
    confidence: float = Field(ge=0.0, le=1.0)
    description: str = Field(min_length=1)


class DocumentEstimateFinding(BaseModel):
    """Strict Pydantic schema for multimodal Document AI PDF/TXT extraction."""

    reference: str | None = None
    vehicle: str | None = None
    zone_text: str | None = None
    zone_code: Literal["front", "rear", "left_side", "unspecified"] = "unspecified"
    amount_eur: float | None = Field(default=None, ge=0.0)
    estimate_date: str | None = None
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)


class PolicyRecord(BaseModel):
    """Policy record loaded from policies.json or inline claim metadata."""

    policy_id: str
    product: str
    effective_from: str | None = None
    effective_to: str | None = None
    coverage: list[str] = Field(default_factory=list)
    deductible_eur: float = Field(default=0.0, ge=0.0)


class PolicyAnalysisResult(BaseModel):
    """Structured result of contractual coverage analysis (EvidenceStore-only)."""

    policy_found: bool
    policy_id: str | None = None
    policy_active_on_incident_date: bool | None = None
    is_covered: bool
    is_excluded: bool
    missing_required_evidence: bool
    missing_evidence_reasons: list[str] = Field(default_factory=list)
    matched_clauses: list[PolicyClause] = Field(default_factory=list)
    cited_clause_ids: list[str] = Field(default_factory=list)
    deductible_eur: float | None = None
    repair_estimate_eur: float | None = None
    eligible_amount_eur: float | None = None
    rationale: str


class FraudSignalDetail(BaseModel):
    """Explainable fraud signal with weight, contribution, and supporting evidence IDs."""

    signal_id: str
    description: str
    evidence_ids: list[str] = Field(default_factory=list)
    severity: Literal["low", "medium", "high"]
    weight: float = Field(ge=0.0, le=1.0)
    contribution: float = Field(ge=0.0, le=1.0)


class FraudAssessment(BaseModel):
    """Explainable fraud-risk assessment produced solely from EvidenceStore & policy state."""

    score: float = Field(ge=0.0, le=1.0)
    risk_level: FraudRiskLevel
    signals: list[FraudSignalDetail] = Field(default_factory=list)
    summary_signals: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "Un score ou signal de fraude constitue uniquement un indicateur d'aide a la "
        "verification humaine, jamais une preuve ni une accusation automatique de fraude."
    )


class ConsistencyIssue(BaseModel):
    """Single cross-modal or temporal consistency finding."""

    issue_id: str
    severity: Literal["info", "warning", "contradiction"]
    description: str
    evidence_ids: list[str] = Field(default_factory=list)


class ConsistencyReport(BaseModel):
    """Structured cross-modal consistency report."""

    status: ConsistencyStatus
    issues: list[ConsistencyIssue] = Field(default_factory=list)
    summary_issues: list[str] = Field(default_factory=list)


class DecisionResult(BaseModel):
    """Final traceable decision aligned with RESULTS_EXPECTATIONS.md."""

    claim_id: str
    decision: FinalDecision
    coverage_decision: CoverageDecision
    route: RouteType
    fraud_score: float = Field(ge=0.0, le=1.0)
    fraud_risk: FraudRiskLevel
    fraud_signals: list[str] = Field(default_factory=list)
    eligible_amount_eur: float | None = None
    citations: list[str] = Field(default_factory=list)
    evidence_citations: list[str] = Field(default_factory=list)
    policy_citations: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    needs_human_review: bool
    error_states: list[PipelineErrorCode] = Field(default_factory=list)
    explanation: str


class StageMetric(BaseModel):
    """Wall-clock timing and status for a single deterministic pipeline stage."""

    stage: str
    duration_ms: float = Field(ge=0.0)
    status: Literal["ok", "warning", "error"] = "ok"
    detail: str | None = None


class ProcessingTelemetry(BaseModel):
    """Operational telemetry collected per claim execution."""

    total_duration_ms: float = Field(ge=0.0)
    stage_metrics: list[StageMetric] = Field(default_factory=list)
    provider_mode: str = "local_deterministic"
    estimated_cost_usd: float = 0.0
    schema_retries: int = 0
    evidence_store_valid: bool = True
    citations_valid: bool = True


class ValidatedAttachment(BaseModel):
    """Metadata produced during ingestion & security validation."""

    path: str
    resolved_path: str | None = None
    modality: Literal["image_svg", "image_raster", "document_pdf", "document_text", "unsupported"]
    is_valid: bool
    size_bytes: int = 0
    error_code: PipelineErrorCode | None = None
    error_message: str | None = None


class ClaimProcessingReport(BaseModel):
    """Complete end-to-end output returned by VeriClaimOrchestrator."""

    claim_id: str
    validated_attachments: list[ValidatedAttachment] = Field(default_factory=list)
    evidence_store: EvidenceStore
    policy_analysis: PolicyAnalysisResult
    consistency_report: ConsistencyReport
    fraud_assessment: FraudAssessment
    decision: DecisionResult
    settlement_letter: str
    telemetry: ProcessingTelemetry
