"""Tests proving BlindArbiter operates strictly without raw document access."""

from __future__ import annotations

import ast
import shutil
from pathlib import Path

from vericlaim.analysis import (
    ConsistencyAuditor,
    FraudRiskEngine,
    PolicyAnalyzer,
    load_contract_clauses,
)
from vericlaim.config import Settings
from vericlaim.decision import BlindArbiter
from vericlaim.evaluation.benchmark_cases import create_pdf_estimate, create_raster_vehicle_photo
from vericlaim.ingestion import load_policies_catalog
from vericlaim.pipeline import VeriClaimOrchestrator
from vericlaim.schemas import AttachmentSpec, ClaimInput, IncidentInput

_FORBIDDEN_IMPORTS = {"os", "pathlib", "PIL", "cv2", "pdfplumber", "io", "shutil", "tempfile"}


def test_arbiter_module_imports_no_filesystem_or_media_libraries() -> None:
    settings = Settings()
    arbiter_path = settings.repo_root / "src" / "vericlaim" / "decision" / "arbiter.py"
    tree = ast.parse(arbiter_path.read_text(encoding="utf-8"))

    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert not (imported & _FORBIDDEN_IMPORTS), (
        f"Imports interdits dans arbiter.py: {imported & _FORBIDDEN_IMPORTS}"
    )


def test_blind_arbiter_succeeds_after_raw_documents_are_deleted(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_claim_docs"
    raw_dir.mkdir()
    img_path = raw_dir / "left-side.png"
    pdf_path = raw_dir / "estimate.pdf"
    create_raster_vehicle_photo(img_path, damaged=True)
    create_pdf_estimate(
        pdf_path, "DEV-BLIND-1", "VC-01", "portiere avant gauche", 2000.0, "2026-07-02"
    )

    claim = ClaimInput(
        claim_id="CLM-BLIND-001",
        policy_id="POL-SYN-AUTO-001",
        incident=IncidentInput(
            date="2026-07-01",
            type="collision",
            description="Choc lateral gauche en stationnement.",
        ),
        estimated_amount_eur=2000.0,
        attachments=[
            AttachmentSpec(type="image", path=img_path.name),
            AttachmentSpec(type="pdf", path=pdf_path.name),
        ],
    )

    settings = Settings(yolo_model_path=tmp_path / "no_yolo.onnx")
    orchestrator = VeriClaimOrchestrator(settings)
    report = orchestrator.process_claim(claim, base_dir=raw_dir, allowed_roots=(raw_dir,))
    saved_store = report.evidence_store.model_copy(deep=True)

    # Permanently delete all raw claim files on disk
    shutil.rmtree(raw_dir)
    assert not raw_dir.exists()

    # Re-run downstream analysis + BlindArbiter with ZERO raw files available
    clauses = load_contract_clauses(settings.contract_path)
    policies = load_policies_catalog(settings.synthetic_dir / "policies.json")
    policy_analyzer = PolicyAnalyzer(clauses, policies)
    consistency = ConsistencyAuditor().audit(saved_store, policy_analyzer.analyze(saved_store))
    policy_res = policy_analyzer.analyze(saved_store)
    fraud_res = FraudRiskEngine().evaluate(saved_store, policy_res, consistency)

    arbiter = BlindArbiter(valid_clause_ids=policy_analyzer.valid_clause_ids)
    blind_decision = arbiter.decide(
        evidence_store=saved_store,
        policy_analysis=policy_res,
        fraud_assessment=fraud_res,
        consistency=consistency,
    )

    assert blind_decision.decision == "covered"
    assert blind_decision.eligible_amount_eur == 1700.0
    assert "C-01" in blind_decision.citations
    assert "C-05" in blind_decision.citations
