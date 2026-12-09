"""End-to-end validation of the starter sample claim and 4 synthetic cases."""

from __future__ import annotations

import json

from vericlaim.config import Settings
from vericlaim.ingestion import load_claim_by_id, load_expected_results
from vericlaim.pipeline import VeriClaimOrchestrator


def test_sample_claim_demo_matches_expected_facts() -> None:
    settings = Settings()
    orchestrator = VeriClaimOrchestrator(settings)
    claim, base_dir = load_claim_by_id("CLM-DEMO-001", settings)
    expected_store = json.loads(
        (settings.sample_claim_dir / "expected-evidence-store.json").read_text(encoding="utf-8")
    )

    report = orchestrator.process_claim(claim, base_dir=base_dir)
    assert report.decision.decision == "covered"
    assert report.decision.route == "automatic"
    assert report.decision.eligible_amount_eur == 1550.0
    assert report.telemetry.evidence_store_valid
    assert report.telemetry.citations_valid

    produced_ids = report.evidence_store.evidence_ids()
    for exp_item in expected_store["evidences"]:
        if exp_item["source_type"] in {"form", "pdf", "image"}:
            assert exp_item["evidence_id"] in produced_ids


def test_all_four_synthetic_cases_match_expected_results() -> None:
    settings = Settings()
    orchestrator = VeriClaimOrchestrator(settings)
    expected_map = load_expected_results(settings.synthetic_dir / "expected-results.json")

    for claim_id, expected in expected_map.items():
        claim, base_dir = load_claim_by_id(claim_id, settings)
        report = orchestrator.process_claim(claim, base_dir=base_dir)
        dec = report.decision

        assert dec.coverage_decision == expected["coverage_decision"], claim_id
        assert dec.route == expected["route"], claim_id
        assert dec.fraud_risk == expected["fraud_risk"], claim_id
        for required_clause in expected["required_citations"]:
            assert required_clause in dec.citations, f"{claim_id} missing {required_clause}"
        assert report.telemetry.evidence_store_valid
        assert report.telemetry.citations_valid

    # Explicit deductible calculation verification for CLM-SYN-001 (1850 - 300 = 1550)
    c1_claim, c1_dir = load_claim_by_id("CLM-SYN-001", settings)
    r1 = orchestrator.process_claim(c1_claim, base_dir=c1_dir)
    assert r1.decision.eligible_amount_eur == 1550.0
    assert r1.decision.needs_human_review is False

    # Explicit non-accusatory framing for CLM-SYN-003
    c3_claim, c3_dir = load_claim_by_id("CLM-SYN-003", settings)
    r3 = orchestrator.process_claim(c3_claim, base_dir=c3_dir)
    assert r3.decision.needs_human_review is True
    assert "ne constituent pas une preuve" in r3.decision.explanation.lower()
