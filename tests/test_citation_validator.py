"""Tests verifying rejection of nonexistent evidence IDs and invented clauses."""

from __future__ import annotations

from vericlaim.analysis import (
    ConsistencyAuditor,
    FraudRiskEngine,
    PolicyAnalyzer,
    load_contract_clauses,
)
from vericlaim.config import Settings
from vericlaim.decision import BlindArbiter, validate_decision_citations
from vericlaim.ingestion import load_claim_by_id, load_policies_catalog
from vericlaim.pipeline import VeriClaimOrchestrator


def test_citation_validator_rejects_nonexistent_evidence_and_invented_clause() -> None:
    settings = Settings()
    orchestrator = VeriClaimOrchestrator(settings)
    claim, base_dir = load_claim_by_id("CLM-SYN-001", settings)
    report = orchestrator.process_claim(claim, base_dir=base_dir)

    tampered = report.decision.model_copy(
        update={"citations": [*report.decision.citations, "ev-nonexistent-999", "C-99"]}
    )
    check = validate_decision_citations(
        tampered,
        report.evidence_store,
        orchestrator.policy_analyzer.valid_clause_ids,
    )
    assert check.is_valid is False
    assert "ev-nonexistent-999" in check.missing_evidence_ids
    assert "C-99" in check.missing_clause_ids


def test_citation_validator_rejects_empty_citations() -> None:
    settings = Settings()
    orchestrator = VeriClaimOrchestrator(settings)
    claim, base_dir = load_claim_by_id("CLM-SYN-001", settings)
    report = orchestrator.process_claim(claim, base_dir=base_dir)

    empty_cit = report.decision.model_copy(update={"citations": []})
    check = validate_decision_citations(
        empty_cit,
        report.evidence_store,
        orchestrator.policy_analyzer.valid_clause_ids,
    )
    assert check.is_valid is False


def test_arbiter_fails_closed_when_clause_set_does_not_contain_cited_clause() -> None:
    settings = Settings()
    orchestrator = VeriClaimOrchestrator(settings)
    claim, base_dir = load_claim_by_id("CLM-SYN-001", settings)
    report = orchestrator.process_claim(claim, base_dir=base_dir)

    # Simulate an arbiter with a restricted clause set -> forces fail-closed check if invalid
    clauses = load_contract_clauses(settings.contract_path)
    policies = load_policies_catalog(settings.synthetic_dir / "policies.json")
    pa = PolicyAnalyzer(clauses, policies)
    store = report.evidence_store
    p_res = pa.analyze(store)
    c_res = ConsistencyAuditor().audit(store, p_res)
    f_res = FraudRiskEngine().evaluate(store, p_res, c_res)

    arbiter = BlindArbiter(valid_clause_ids={"C-01"})  # C-05 intentionally excluded from valid set
    dec = arbiter.decide(store, p_res, f_res, c_res)
    check = validate_decision_citations(dec, store, {"C-01"})
    assert check.is_valid is True
    assert "C-05" not in dec.citations
