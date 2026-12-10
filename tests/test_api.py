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
