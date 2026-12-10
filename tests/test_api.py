"""FastAPI integration tests covering built-in cases and secure uploads."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from vericlaim.api import create_app
from vericlaim.config import Settings
from vericlaim.evaluation.benchmark_cases import create_pdf_estimate, create_raster_vehicle_photo


def _api_settings(tmp_path: Path) -> Settings:
    return Settings(yolo_model_path=tmp_path / "no_yolo.onnx")


def test_api_health_cases_and_process() -> None:
    client = TestClient(create_app(Settings()))

    res_health = client.get("/health")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "ok"

    res_cases = client.get("/cases")
    assert res_cases.status_code == 200
    assert "CLM-SYN-001" in res_cases.json()["cases"]

    res_proc = client.post("/claims/process", json={"claim_id": "CLM-SYN-001"})
    assert res_proc.status_code == 200
    body = res_proc.json()
    assert body["decision"]["decision"] == "covered"
    assert body["decision"]["eligible_amount_eur"] == 1550.0


def test_api_upload_valid_and_rejects_disallowed_extension(tmp_path: Path) -> None:
    client = TestClient(create_app(_api_settings(tmp_path)))
    img_path = tmp_path / "left-side.png"
    pdf_path = tmp_path / "estimate.pdf"
    create_raster_vehicle_photo(img_path, damaged=True)
    create_pdf_estimate(
        pdf_path, "DEV-API-1", "VC-01", "portiere avant gauche", 1900.0, "2026-10-02"
    )

    claim_payload = {
        "claim_id": "CLM-API-001",
        "policy_id": "POL-SYN-AUTO-001",
        "incident": {
            "date": "2026-10-01",
            "type": "collision",
            "description": "Choc lateral gauche en stationnement.",
        },
        "estimated_amount_eur": 1900,
        "attachments": [
            {"type": "image", "path": "left-side.png"},
            {"type": "pdf", "path": "estimate.pdf"},
        ],
    }

    res = client.post(
        "/claims/upload",
        data={"claim_json": json.dumps(claim_payload)},
        files=[
            ("files", ("left-side.png", img_path.read_bytes(), "image/png")),
            ("files", ("estimate.pdf", pdf_path.read_bytes(), "application/pdf")),
        ],
    )
    assert res.status_code == 200
    assert res.json()["decision"]["decision"] == "covered"
    assert res.json()["decision"]["eligible_amount_eur"] == 1600.0

    bad_res = client.post(
        "/claims/upload",
        data={"claim_json": json.dumps(claim_payload)},
        files=[("files", ("malware.exe", b"MZ...", "application/octet-stream"))],
    )
    assert bad_res.status_code == 400


def test_api_submit_form_without_raw_json(tmp_path: Path) -> None:
    client = TestClient(create_app(_api_settings(tmp_path)))
    img_path = tmp_path / "left-side.png"
    pdf_path = tmp_path / "estimate.pdf"
    create_raster_vehicle_photo(img_path, damaged=True)
    create_pdf_estimate(
        pdf_path, "DEV-FORM-1", "VC-01", "portiere avant gauche", 2000.0, "2026-10-02"
    )

    res = client.post(
        "/claims/submit-form",
        data={
            "claim_id": "CLM-FORM-001",
            "policy_id": "POL-SYN-AUTO-001",
            "incident_date": "2026-10-01",
            "incident_type": "collision",
            "description": "Choc lateral gauche en stationnement.",
            "estimated_amount_eur": "2000",
            "location": "Casablanca",
        },
        files=[
            ("files", ("left-side.png", img_path.read_bytes(), "image/png")),
            ("files", ("estimate.pdf", pdf_path.read_bytes(), "application/pdf")),
        ],
    )
    assert res.status_code == 200
    body = res.json()
    assert body["decision"]["decision"] == "covered"
    assert body["decision"]["eligible_amount_eur"] == 1700.0


def test_axa_web_portal_and_rich_api_endpoints(tmp_path: Path) -> None:
    client = TestClient(create_app(_api_settings(tmp_path)))

    res_root = client.get("/")
    assert res_root.status_code == 200
    assert "AXA VeriClaim" in res_root.text

    res_logo = client.get("/static/assets/axa-logo.svg")
    assert res_logo.status_code == 200
    assert "#00008F" in res_logo.text

    res_cfg = client.get("/api/runtime-config")
    assert res_cfg.status_code == 200
    cfg_data = res_cfg.json()
    assert "default_provider" in cfg_data
    assert "configured_keys" in cfg_data

    res_pol = client.get("/api/policies")
    assert res_pol.status_code == 200
    assert len(res_pol.json()["policies"]) >= 1

    res_cat = client.get("/api/cases-catalog")
    assert res_cat.status_code == 200
    assert any(c["claim_id"] == "CLM-SYN-001" for c in res_cat.json()["cases"])

    res_proc = client.post(
        "/api/claims/process-case",
        json={"claim_id": "CLM-SYN-001", "provider": "local"},
    )
    assert res_proc.status_code == 200
    proc_body = res_proc.json()
    assert proc_body["report"]["decision"]["decision"] == "covered"
    assert len(proc_body["media"]) >= 1

    res_pert = client.post(
        "/api/claims/perturb",
        json={"scenario": "backdated_inflated", "provider": "local"},
    )
    assert res_pert.status_code == 200
    assert res_pert.json()["report"]["decision"]["route"] == "fraud_review"

    res_eval = client.get("/api/evaluation")
    assert res_eval.status_code == 200
    assert "starter_synthetic" in res_eval.json()["summary"]

    res_bad_fig = client.get("/api/figures/../../etc/passwd")
    assert res_bad_fig.status_code in {400, 404}

    # Test custom inline policy submission via /api/claims/submit-web
    img_path = tmp_path / "left-side.png"
    pdf_path = tmp_path / "estimate.pdf"
    create_raster_vehicle_photo(img_path, damaged=True)
    create_pdf_estimate(
        pdf_path, "DEV-WEB-1", "VC-01", "portiere avant gauche", 2100.0, "2026-10-02"
    )
    custom_policy = {
        "policy_id": "POL-AXA-CUSTOM-99",
        "coverage": "collision_damage,third_party_liability",
        "deductible_eur": 250.0,
        "effective_from": "2026-01-01",
        "effective_to": "2026-12-31",
    }
    res_web = client.post(
        "/api/claims/submit-web",
        data={
            "claim_id": "CLM-WEB-CUSTOM-1",
            "incident_date": "2026-10-01",
            "incident_type": "collision",
            "description": "Choc lateral gauche sur la portiere avant gauche.",
            "estimated_amount_eur": "2100",
            "custom_policy_json": json.dumps(custom_policy),
            "provider": "local",
        },
        files=[
            ("files", ("left-side.png", img_path.read_bytes(), "image/png")),
            ("files", ("estimate.pdf", pdf_path.read_bytes(), "application/pdf")),
        ],
    )
    assert res_web.status_code == 200
    web_body = res_web.json()
    assert web_body["report"]["decision"]["decision"] == "covered"
    assert web_body["report"]["decision"]["eligible_amount_eur"] == 1850.0
    assert len(web_body["media"]) == 1
