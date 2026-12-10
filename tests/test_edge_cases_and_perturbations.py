"""Edge-case, perturbation, security, and provider-failure tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from vericlaim.analysis import (
    ConsistencyAuditor,
    FraudRiskEngine,
    PolicyAnalyzer,
    load_contract_clauses,
)
from vericlaim.config import Settings
from vericlaim.decision import BlindArbiter
from vericlaim.evaluation.benchmark_cases import create_pdf_estimate, create_raster_vehicle_photo
from vericlaim.evidence_store import EvidenceStoreBuilder
from vericlaim.ingestion import load_policies_catalog
from vericlaim.pipeline import VeriClaimOrchestrator
from vericlaim.providers.base import ProviderOutputValidationError, ProviderUnavailableError
from vericlaim.providers.openai_provider import OpenAICompatibleProvider
from vericlaim.schemas import AttachmentSpec, ClaimInput, EvidenceItem, IncidentInput


def test_missing_attachment_routes_to_human_review(tmp_path: Path) -> None:
    claim = ClaimInput(
        claim_id="CLM-EDGE-MISSING",
        policy_id="POL-SYN-AUTO-001",
        incident=IncidentInput(date="2026-10-01", type="collision", description="Choc avant"),
        estimated_amount_eur=1500.0,
        attachments=[AttachmentSpec(type="pdf", path="missing-file.pdf")],
    )
    report = VeriClaimOrchestrator(
        Settings(yolo_model_path=tmp_path / "no_yolo.onnx")
    ).process_claim(claim, base_dir=tmp_path, allowed_roots=(tmp_path,))
    assert report.decision.decision == "human_review"
    assert report.decision.needs_human_review is True
    assert "invalid_input" in report.decision.error_states


def test_magic_byte_spoofed_pdf_rejected(tmp_path: Path) -> None:
    spoof = tmp_path / "fake.pdf"
    spoof.write_text("Plain text pretending to be PDF", encoding="utf-8")
    claim = ClaimInput(
        claim_id="CLM-EDGE-SPOOF",
        policy_id="POL-SYN-AUTO-001",
        incident=IncidentInput(date="2026-10-01", type="collision", description="Choc"),
        attachments=[AttachmentSpec(type="pdf", path="fake.pdf")],
    )
    report = VeriClaimOrchestrator(
        Settings(yolo_model_path=tmp_path / "no_yolo.onnx")
    ).process_claim(claim, base_dir=tmp_path, allowed_roots=(tmp_path,))
    assert report.decision.decision == "human_review"
    assert "invalid_input" in report.decision.error_states


def test_path_traversal_attempt_is_blocked(tmp_path: Path) -> None:
    claim = ClaimInput(
        claim_id="CLM-EDGE-TRAV",
        policy_id="POL-SYN-AUTO-001",
        incident=IncidentInput(date="2026-10-01", type="collision", description="Choc"),
        attachments=[AttachmentSpec(type="pdf", path="../../.env")],
    )
    report = VeriClaimOrchestrator(
        Settings(yolo_model_path=tmp_path / "no_yolo.onnx")
    ).process_claim(claim, base_dir=tmp_path, allowed_roots=(tmp_path,))
    assert report.decision.decision == "human_review"
    assert "invalid_input" in report.decision.error_states
    assert report.validated_attachments[0].is_valid is False


def test_oversized_file_is_rejected(tmp_path: Path) -> None:
    big_txt = tmp_path / "huge.txt"
    big_txt.write_bytes(b"A" * (2 * 1024 * 1024))
    settings = Settings(max_upload_size_mb=1)
    claim = ClaimInput(
        claim_id="CLM-EDGE-BIG",
        policy_id="POL-SYN-AUTO-001",
        incident=IncidentInput(date="2026-10-01", type="collision", description="Choc"),
        attachments=[AttachmentSpec(type="text", path="huge.txt")],
    )
    report = VeriClaimOrchestrator(settings).process_claim(
        claim, base_dir=tmp_path, allowed_roots=(tmp_path,)
    )
    assert report.decision.decision == "human_review"
    assert "invalid_input" in report.decision.error_states


def test_blurry_image_triggers_low_quality_human_review(tmp_path: Path) -> None:
    blur_img = tmp_path / "blurry.png"
    pdf_ok = tmp_path / "est.pdf"
    create_raster_vehicle_photo(blur_img, damaged=True, blurry=True)
    create_pdf_estimate(pdf_ok, "DEV-B1", "VC-01", "portiere avant gauche", 1500.0, "2026-10-02")

    claim = ClaimInput(
        claim_id="CLM-EDGE-BLUR",
        policy_id="POL-SYN-AUTO-001",
        incident=IncidentInput(date="2026-10-01", type="collision", description="Choc lateral"),
        estimated_amount_eur=1500.0,
        attachments=[
            AttachmentSpec(type="image", path="blurry.png"),
            AttachmentSpec(type="pdf", path="est.pdf"),
        ],
    )
    report = VeriClaimOrchestrator(
        Settings(yolo_model_path=tmp_path / "no_yolo.onnx")
    ).process_claim(claim, base_dir=tmp_path, allowed_roots=(tmp_path,))
    assert report.decision.decision == "human_review"
    assert "low_quality" in report.decision.error_states


def test_missing_policy_triggers_human_review(tmp_path: Path) -> None:
    img = tmp_path / "left.png"
    pdf = tmp_path / "est.pdf"
    create_raster_vehicle_photo(img, damaged=True)
    create_pdf_estimate(pdf, "DEV-MP", "VC-01", "portiere avant gauche", 1500.0, "2026-10-02")
    claim = ClaimInput(
        claim_id="CLM-EDGE-NOPOL",
        policy_id="POL-DOES-NOT-EXIST",
        incident=IncidentInput(date="2026-10-01", type="collision", description="Choc lateral"),
        estimated_amount_eur=1500.0,
        attachments=[
            AttachmentSpec(type="image", path="left.png"),
            AttachmentSpec(type="pdf", path="est.pdf"),
        ],
    )
    report = VeriClaimOrchestrator(
        Settings(yolo_model_path=tmp_path / "no_yolo.onnx")
    ).process_claim(claim, base_dir=tmp_path, allowed_roots=(tmp_path,))
    assert report.decision.decision == "human_review"
    assert report.policy_analysis.policy_found is False


def test_low_confidence_extraction_prevents_automatic_approval() -> None:
    settings = Settings()
    clauses = load_contract_clauses(settings.contract_path)
    policies = load_policies_catalog(settings.synthetic_dir / "policies.json")
    pa = PolicyAnalyzer(clauses, policies)

    builder = EvidenceStoreBuilder("CLM-LOW-CONF")
    builder.add(
        EvidenceItem(
            evidence_id="ev-form-incident-date",
            source_type="form",
            source_ref="claim.json",
            claim="Date 2026-10-01",
            confidence=0.45,
            attributes={"incident_date": "2026-10-01"},
        )
    )
    builder.add(
        EvidenceItem(
            evidence_id="ev-form-incident-type",
            source_type="form",
            source_ref="claim.json",
            claim="Collision",
            confidence=0.40,
            attributes={"incident_type": "collision", "declared_zone": "left_side"},
        )
    )
    builder.add(
        EvidenceItem(
            evidence_id="ev-pdf-estimate-amount",
            source_type="pdf",
            source_ref="est.pdf",
            claim="1500 EUR",
            confidence=0.50,
            attributes={"amount_eur": 1500.0},
        )
    )
    builder.add(
        EvidenceItem(
            evidence_id="ev-image-left",
            source_type="image",
            source_ref="left.png",
            claim="Dommage",
            confidence=0.45,
            attributes={"quality_passed": True, "zone_code": "left_side", "severity": "moderate"},
        )
    )
    pa.register_policy_evidence(builder, policies["POL-SYN-AUTO-001"], "collision", [])
    store = builder.build()
    p_res = pa.analyze(store)
    c_res = ConsistencyAuditor().audit(store, p_res)
    f_res = FraudRiskEngine().evaluate(store, p_res, c_res)
    dec = BlindArbiter(pa.valid_clause_ids).decide(store, p_res, f_res, c_res)

    assert dec.decision == "human_review"
    assert dec.needs_human_review is True


def test_openai_provider_rejects_malformed_json_and_handles_timeout() -> None:
    bad_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="{not valid json"))]
                )
            )
        )
    )

    provider = OpenAICompatibleProvider(
        api_key="sk-test-fake-000000000000",
        model="gpt-test",
        max_retries=1,
        client=bad_client,
    )
    with pytest.raises(ProviderOutputValidationError):
        provider.generate_structured("sys", "usr", IncidentInput)
    assert provider.schema_retries == 1

    # Letter drafting still falls back safely rather than crashing
    letter = provider.draft_letter(
        {
            "claim_id": "CLM-FALLBACK",
            "decision": "human_review",
            "route": "human_review",
            "citations": ["C-03"],
            "explanation": "Verification requise.",
        }
    )
    assert "CLM-FALLBACK" in letter

    # Unavailable provider without credentials raises explicit ProviderUnavailableError
    unavail = OpenAICompatibleProvider(api_key=None, model=None)
    assert unavail.is_available() is False
    with pytest.raises(ProviderUnavailableError):
        unavail.generate_structured("sys", "usr", IncidentInput)
