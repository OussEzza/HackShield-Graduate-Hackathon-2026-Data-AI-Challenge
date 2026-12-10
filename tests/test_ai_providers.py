"""Tests for Gemini Multimodal, YOLOv8 ONNX, Groq/Ollama factories, and Hybrid Policy RAG."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fpdf import FPDF

from vericlaim.analysis import HybridPolicyRAG, load_contract_clauses
from vericlaim.config import Settings
from vericlaim.evaluation.benchmark_cases import create_raster_vehicle_photo
from vericlaim.pipeline import VeriClaimOrchestrator
from vericlaim.providers import (
    GeminiMultimodalProvider,
    OpenAICompatibleProvider,
    ProviderOutputValidationError,
    ProviderUnavailableError,
    YOLOv8VehiDEVisionProvider,
    build_llm_provider,
    build_vision_provider,
    render_annotated_image,
)
from vericlaim.providers.yolo_onnx_provider import (
    DEFAULT_VEHIDE_CLASSES,
    decode_yolov8_output,
    letterbox_image,
)
from vericlaim.schemas import AttachmentSpec, ClaimInput, IncidentInput


class _MockHTTPClient:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def post(self, url: str, **kwargs: object) -> object:
        self.calls += 1
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _gemini_response(text_payload: str) -> object:
    body = {
        "candidates": [{"content": {"parts": [{"text": text_payload}]}}],
        "usageMetadata": {"totalTokenCount": 140},
    }
    return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)


def test_gemini_provider_vision_pdf_retry_and_secret_redaction(tmp_path: Path) -> None:
    img_path = tmp_path / "car-photo.png"
    create_raster_vehicle_photo(img_path, damaged=True)

    pdf_path = tmp_path / "scanned.pdf"
    blank = FPDF()
    blank.add_page()
    blank.output(str(pdf_path))

    vision_json = json.dumps(
        {
            "zone": "portiere avant gauche",
            "zone_code": "left_side",
            "damage_types": ["dent", "scratch"],
            "severity": "moderate",
            "confidence": 0.91,
            "description": "Enfoncement visible sur la portiere avant gauche.",
        }
    )
    doc_json = json.dumps(
        {
            "reference": "DEV-GEM-1",
            "vehicle": "Citadine Test",
            "zone_text": "portiere avant gauche",
            "zone_code": "left_side",
            "amount_eur": 1900.0,
            "estimate_date": "2026-11-18",
            "confidence": 0.93,
        }
    )

    mock_http = _MockHTTPClient(
        [
            _gemini_response(vision_json),
            _gemini_response(doc_json),
        ]
    )
    gemini = GeminiMultimodalProvider(
        api_key="AIzaSyFakeSecretKeyValue123456",
        model="gemini-2.5-flash",
        http_client=mock_http,  # type: ignore[arg-type]
    )

    orchestrator = VeriClaimOrchestrator(
        Settings(),
        llm_provider=gemini,
        vision_provider=gemini,
    )
    claim = ClaimInput(
        claim_id="CLM-GEM-001",
        policy_id="POL-SYN-AUTO-001",
        incident=IncidentInput(
            date="2026-11-17",
            type="collision",
            description="Choc lateral gauche en stationnement.",
        ),
        estimated_amount_eur=1900.0,
        attachments=[
            AttachmentSpec(type="image", path=img_path.name),
            AttachmentSpec(type="pdf", path=pdf_path.name),
        ],
    )
    report = orchestrator.process_claim(claim, base_dir=tmp_path, allowed_roots=(tmp_path,))
    assert report.decision.decision == "covered"
    assert report.decision.eligible_amount_eur == 1600.0
    assert gemini.last_token_count == 280

    # Malformed JSON -> 1 retry -> ProviderOutputValidationError
    bad_http = _MockHTTPClient([_gemini_response("{bad"), _gemini_response("{still_bad")])
    bad_gemini = GeminiMultimodalProvider(
        api_key="AIzaSyFakeSecretKeyValue123456",
        http_client=bad_http,  # type: ignore[arg-type]
    )
    with pytest.raises(ProviderOutputValidationError):
        bad_gemini.analyze_image(img_path)
    assert bad_gemini.schema_retries == 1

    # Network error redacts any leaked key string
    err_http = _MockHTTPClient([RuntimeError("Connection failed api_key=AIzaSySecret999999")])
    err_gemini = GeminiMultimodalProvider(
        api_key="AIzaSyFakeSecretKeyValue123456",
        http_client=err_http,  # type: ignore[arg-type]
    )
    with pytest.raises(ProviderUnavailableError) as exc_info:
        err_gemini.analyze_image(img_path)
    assert "AIzaSySecret999999" not in str(exc_info.value)


def test_yolov8_onnx_decoder_inference_and_fallback(tmp_path: Path) -> None:
    missing_onnx = tmp_path / "missing_vehide.onnx"
    yolo_missing = YOLOv8VehiDEVisionProvider(model_path=missing_onnx)
    assert yolo_missing.is_available() is False

    # Construct synthetic [1, 4 + 8, 2] YOLOv8 output tensor
    raw = np.zeros((1, 4 + len(DEFAULT_VEHIDE_CLASSES), 2), dtype=np.float32)
    # Candidate 0: bumper_damage (index 6) at center (320, 320), size 180x140
    raw[0, 0, 0] = 320.0
    raw[0, 1, 0] = 320.0
    raw[0, 2, 0] = 180.0
    raw[0, 3, 0] = 140.0
    raw[0, 4 + 6, 0] = 0.88
    # Candidate 1: below confidence threshold
    raw[0, 4 + 0, 1] = 0.05

    detections = decode_yolov8_output(
        raw,
        orig_shape=(320, 480),
        scale=1.0,
        pad_xy=(80, 160),
        classes=DEFAULT_VEHIDE_CLASSES,
        conf_threshold=0.25,
        iou_threshold=0.45,
    )
    assert len(detections) == 1
    assert detections[0].label == "vo_kinh"
    assert detections[0].label_fr == "vitrage brise (vo_kinh)"
    assert detections[0].confidence == pytest.approx(0.88, abs=1e-4)

    img_path = tmp_path / "vehicle.png"
    create_raster_vehicle_photo(img_path, damaged=True)
    letterboxed, _, _ = letterbox_image(np.zeros((320, 480, 3), dtype=np.uint8), target_size=640)
    assert letterboxed.shape == (1, 3, 640, 640)

    mock_session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="images", shape=[1, 3, 640, 640])],
        run=lambda _out, _feed: [raw],
    )
    yolo = YOLOv8VehiDEVisionProvider(
        model_path=missing_onnx,
        session=mock_session,
    )
    assert yolo.is_available() is True
    result = yolo.analyze_image(img_path)
    assert result["severity"] in {"minor", "moderate", "major"}
    assert result["damage_types"] == ["vitrage brise (vo_kinh)"]
    assert len(result["detections"]) == 1

    annotated_png = render_annotated_image(img_path, result["detections"])
    assert annotated_png.startswith(b"\x89PNG\r\n\x1a\n")


def test_provider_factories_and_hybrid_policy_rag(tmp_path: Path) -> None:
    s_gemini = Settings(
        llm_provider="gemini",
        gemini_api_key="fake-gemini-key",
        yolo_model_path=tmp_path / "no_yolo.onnx",
    )
    llm = build_llm_provider(s_gemini)
    vis = build_vision_provider(s_gemini, llm)
    assert isinstance(llm, GeminiMultimodalProvider)
    assert isinstance(vis, GeminiMultimodalProvider)

    s_groq = Settings(llm_provider="groq", groq_api_key="fake-groq-key")
    groq = build_llm_provider(s_groq)
    assert isinstance(groq, OpenAICompatibleProvider)
    assert groq.name == "groq"

    s_ollama = Settings(llm_provider="ollama")
    ollama = build_llm_provider(s_ollama)
    assert isinstance(ollama, OpenAICompatibleProvider)
    assert ollama.name == "ollama"

    clauses = load_contract_clauses(Settings().contract_path)
    rag = HybridPolicyRAG(clauses)
    mech_scores = rag.retrieve("mechanical failure without collision excluded")
    assert mech_scores["C-02"].bm25_score > 0
    assert mech_scores["C-02"].rrf_score >= mech_scores["C-05"].rrf_score


def test_real_local_vehide_onnx_model_when_present(tmp_path: Path) -> None:
    settings = Settings()
    if not settings.yolo_model_path.exists():
        pytest.skip("Optional local VehiDE ONNX weights not downloaded locally")

    yolo = YOLOv8VehiDEVisionProvider(
        model_path=settings.yolo_model_path,
        conf_threshold=settings.yolo_conf_threshold,
        iou_threshold=settings.yolo_iou_threshold,
    )
    assert yolo.is_available() is True
    assert len(yolo._classes) == 7

    img_path = tmp_path / "sample.png"
    create_raster_vehicle_photo(img_path, damaged=True)
    result = yolo.analyze_image(img_path)
    assert result["severity"] in {"none", "minor", "moderate", "major"}
    assert "VehiDE" in result["capability_note"]
