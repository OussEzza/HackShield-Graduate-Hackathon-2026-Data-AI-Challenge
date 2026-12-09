"""Unit tests for SVG, raster OpenCV, and real PDF multimodal extractors."""

from __future__ import annotations

from pathlib import Path

from vericlaim.config import Settings
from vericlaim.evaluation.benchmark_cases import create_pdf_estimate, create_raster_vehicle_photo
from vericlaim.extractors import extract_document_evidences, extract_image_evidences
from vericlaim.schemas import ValidatedAttachment


def test_real_pdf_extraction_via_pdfplumber(tmp_path: Path) -> None:
    pdf_path = tmp_path / "devis-garage.pdf"
    create_pdf_estimate(
        pdf_path,
        ref="DEV-PDF-99",
        vehicle="Vehicule Test",
        zone="pare-chocs avant",
        amount_eur=2450.0,
        quote_date="2026-09-14",
    )
    att = ValidatedAttachment(
        path=pdf_path.name,
        resolved_path=str(pdf_path),
        modality="document_pdf",
        is_valid=True,
        size_bytes=pdf_path.stat().st_size,
    )
    out = extract_document_evidences(att)
    assert not out.error_codes
    by_id = {ev.evidence_id: ev for ev in out.evidences}
    assert by_id["ev-pdf-estimate-amount"].attributes["amount_eur"] == 2450.0
    assert by_id["ev-pdf-estimate-date"].attributes["estimate_date"] == "2026-09-14"
    assert by_id["ev-pdf-estimate-zone"].attributes["zone_code"] == "front"


def test_raster_png_quality_and_damage_saliency(tmp_path: Path) -> None:
    good_png = tmp_path / "left-side-damage.png"
    dark_png = tmp_path / "dark.png"
    create_raster_vehicle_photo(good_png, damaged=True)
    create_raster_vehicle_photo(dark_png, damaged=True, dark=True)

    out_ok = extract_image_evidences(
        ValidatedAttachment(
            path=good_png.name,
            resolved_path=str(good_png),
            modality="image_raster",
            is_valid=True,
            size_bytes=good_png.stat().st_size,
        )
    )
    assert not out_ok.error_codes
    assert out_ok.evidences[0].attributes["quality_passed"] is True
    assert out_ok.evidences[0].attributes["severity"] in {"minor", "moderate"}

    out_dark = extract_image_evidences(
        ValidatedAttachment(
            path=dark_png.name,
            resolved_path=str(dark_png),
            modality="image_raster",
            is_valid=True,
            size_bytes=dark_png.stat().st_size,
        )
    )
    assert "low_quality" in out_dark.error_codes
    assert out_dark.evidences[0].attributes["quality_passed"] is False


def test_svg_extraction_handles_starter_images() -> None:
    settings = Settings()
    left_svg = settings.sample_claim_dir / "damage-left-side.svg"
    out = extract_image_evidences(
        ValidatedAttachment(
            path=left_svg.name,
            resolved_path=str(left_svg),
            modality="image_svg",
            is_valid=True,
            size_bytes=left_svg.stat().st_size,
        )
    )
    assert not out.error_codes
    assert out.evidences[0].attributes["zone_code"] == "left_side"
    assert out.evidences[0].attributes["severity"] == "moderate"
