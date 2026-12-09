"""Image quality assessment and vehicle-damage evidence extraction (SVG + Raster)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from defusedxml import DefusedXmlException
from defusedxml import ElementTree as SafeET
from PIL import Image, UnidentifiedImageError

from vericlaim.config import IMAGE_QUALITY
from vericlaim.evidence_store import make_evidence_slug
from vericlaim.providers.base import (
    ProviderOutputValidationError,
    ProviderUnavailableError,
    VisionProvider,
)
from vericlaim.providers.local_provider import LocalOpenCVVisionProvider
from vericlaim.schemas import EvidenceItem, PipelineErrorCode, ValidatedAttachment

_RED_DAMAGE_COLORS = ("#dc4b4b", "#a82222", "red", "crimson")


@dataclass
class ImageExtractionOutput:
    """Result returned by image analysis including quality flags and error codes."""

    evidences: list[EvidenceItem]
    error_codes: list[PipelineErrorCode]
    warnings: list[str]


def _infer_zone_from_text(text: str, filename: str) -> tuple[str, str]:
    combined = f"{text} {filename}".lower()
    if any(k in combined for k in ("rear-view", "rear_view", "arriere", "rear")):
        return "arriere", "rear"
    if any(k in combined for k in ("portiere avant gauche", "left-side", "left_side", "lateral")):
        return "portiere avant gauche", "left_side"
    if any(k in combined for k in ("pare-chocs avant", "front-bumper", "front_bumper", "avant")):
        return "pare-chocs avant", "front"
    return "zone non specifiee", "unspecified"


def _extract_svg_evidence(path: Path) -> ImageExtractionOutput:
    """Parse synthetic SVG vehicle damage illustrations securely via defusedxml."""
    try:
        raw_xml = path.read_text(encoding="utf-8")
        root = SafeET.fromstring(raw_xml)
    except (UnicodeDecodeError, DefusedXmlException, SafeET.ParseError) as exc:
        return ImageExtractionOutput(
            evidences=[],
            error_codes=["extraction_failed"],
            warnings=[f"Echec d'analyse SVG '{path.name}': {exc}"],
        )

    texts: list[str] = []
    has_damage_marker = False
    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag in {"title", "desc", "text"} and elem.text:
            texts.append(elem.text.strip())
        fill = (elem.attrib.get("fill") or "").lower()
        stroke = (elem.attrib.get("stroke") or "").lower()
        if fill in _RED_DAMAGE_COLORS or stroke in _RED_DAMAGE_COLORS:
            has_damage_marker = True

    combined_text = " | ".join(t for t in texts if t)
    lowered = combined_text.lower()
    zone_label, zone_code = _infer_zone_from_text(combined_text, path.name)

    no_damage_declared = any(
        phrase in lowered
        for phrase in ("aucun dommage notable", "sans dommage", "intact", "intacte")
    )

    stem_clean = path.stem.removeprefix("damage-")
    if has_damage_marker and not no_damage_declared:
        severity = "moderate"
        confidence = 0.90
        claim_text = f"L'image synthetique montre un dommage sur la zone : {zone_label}."
        ev_suffix = f"{make_evidence_slug(stem_clean)}-damage"
    else:
        severity = "none"
        confidence = 0.87
        claim_text = f"La vue ({zone_label}) ne montre pas de dommage notable."
        ev_suffix = f"{make_evidence_slug(stem_clean)}-clear"

    item = EvidenceItem(
        evidence_id=f"ev-image-{ev_suffix}",
        source_type="image",
        source_ref=f"{path.name}#{zone_code}",
        claim=claim_text,
        confidence=confidence,
        attributes={
            "format": "svg",
            "zone": zone_label,
            "zone_code": zone_code,
            "severity": severity,
            "has_damage_marker": has_damage_marker,
            "extracted_labels": texts,
        },
    )
    return ImageExtractionOutput(evidences=[item], error_codes=[], warnings=[])


def _assess_raster_quality(path: Path) -> tuple[bool, dict[str, Any], str | None]:
    """Validate raster image integrity, dimensions, sharpness, and exposure."""
    try:
        with Image.open(path) as pil_img:
            pil_img.verify()
        with Image.open(path) as pil_img:
            width, height = pil_img.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, {"corrupted": True}, f"Image matricielle corrompue '{path.name}': {exc}"

    raw_bytes = np.fromfile(str(path), dtype=np.uint8)
    cv_img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if cv_img is None:
        return False, {"corrupted": True}, f"Echec de decodage OpenCV pour '{path.name}'."

    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))

    metrics = {
        "width_px": width,
        "height_px": height,
        "laplacian_variance": round(laplacian_var, 2),
        "mean_brightness": round(mean_brightness, 2),
    }

    if width < IMAGE_QUALITY.min_width_px or height < IMAGE_QUALITY.min_height_px:
        return (
            False,
            metrics,
            f"Resolution insuffisante ({width}x{height}px < "
            f"{IMAGE_QUALITY.min_width_px}x{IMAGE_QUALITY.min_height_px}px).",
        )
    if laplacian_var < IMAGE_QUALITY.min_laplacian_variance:
        return (
            False,
            metrics,
            f"Image trop floue (variance Laplacien={laplacian_var:.1f} < "
            f"{IMAGE_QUALITY.min_laplacian_variance}).",
        )
    if (
        mean_brightness < IMAGE_QUALITY.min_mean_brightness
        or mean_brightness > IMAGE_QUALITY.max_mean_brightness
    ):
        return (
            False,
            metrics,
            f"Exposition invalide (luminosite moyenne={mean_brightness:.1f}).",
        )

    return True, metrics, None


def _extract_raster_evidence(
    path: Path,
    vision_provider: VisionProvider,
) -> ImageExtractionOutput:
    """Run quality checks and local CV / vision provider analysis on raster images."""
    quality_ok, quality_metrics, quality_reason = _assess_raster_quality(path)
    slug = make_evidence_slug(path.stem)

    if not quality_ok:
        corrupted = bool(quality_metrics.get("corrupted"))
        error_code: PipelineErrorCode = "extraction_failed" if corrupted else "low_quality"
        item = EvidenceItem(
            evidence_id=f"ev-image-{slug}-low-quality",
            source_type="image",
            source_ref=f"{path.name}#quality-check",
            claim=(
                f"Image '{path.name}' inutilisable pour arbitrage automatique : {quality_reason}"
            ),
            confidence=0.25,
            attributes={
                "format": path.suffix.lower().lstrip("."),
                "quality_passed": False,
                "quality_reason": quality_reason,
                **quality_metrics,
            },
        )
        return ImageExtractionOutput(
            evidences=[item],
            error_codes=[error_code],
            warnings=[quality_reason or f"Qualite insuffisante pour {path.name}."],
        )

    try:
        analysis = vision_provider.analyze_image(path)
    except (ProviderUnavailableError, ProviderOutputValidationError, Exception) as exc:
        item = EvidenceItem(
            evidence_id=f"ev-image-{slug}-failed",
            source_type="image",
            source_ref=f"{path.name}#vision-error",
            claim=(f"Echec d'analyse visuelle de '{path.name}' via {vision_provider.name} : {exc}"),
            confidence=0.1,
            attributes={
                "format": path.suffix.lower().lstrip("."),
                "quality_passed": True,
                "provider": vision_provider.name,
                "error": str(exc),
                **quality_metrics,
            },
        )
        return ImageExtractionOutput(
            evidences=[item],
            error_codes=["extraction_failed"],
            warnings=[str(exc)],
        )

    zone_label, inferred_code = _infer_zone_from_text("", path.name)
    provider_zone_code = str(analysis.get("zone_code") or "unspecified")
    final_zone_code = inferred_code if inferred_code != "unspecified" else provider_zone_code
    zone_out = zone_label if inferred_code != "unspecified" else str(analysis["zone"])
    description = analysis.get("description")
    claim_text = (
        f"Analyse visuelle de '{path.name}' ({vision_provider.name}) : severite estimee "
        f"'{analysis['severity']}' (zone : {zone_out})."
    )
    if description:
        claim_text = f"{claim_text} {description}"

    item = EvidenceItem(
        evidence_id=f"ev-image-{slug}",
        source_type="image",
        source_ref=f"{path.name}#{final_zone_code}",
        claim=claim_text,
        confidence=float(analysis["confidence"]),
        attributes={
            "format": path.suffix.lower().lstrip("."),
            "quality_passed": True,
            "zone": zone_out,
            "zone_code": final_zone_code,
            "severity": analysis["severity"],
            "damage_types": analysis.get("damage_types", []),
            "detections": analysis.get("detections", []),
            "description": description,
            "provider": vision_provider.name,
            "edge_density": analysis.get("edge_density"),
            "anomaly_ratio": analysis.get("anomaly_ratio"),
            "capability_note": analysis.get("capability_note"),
            **quality_metrics,
        },
    )
    return ImageExtractionOutput(evidences=[item], error_codes=[], warnings=[])


def extract_image_evidences(
    attachment: ValidatedAttachment,
    vision_provider: VisionProvider | None = None,
) -> ImageExtractionOutput:
    """Dispatch validated image attachments to SVG or raster extraction."""
    if not attachment.is_valid or not attachment.resolved_path:
        return ImageExtractionOutput(
            evidences=[],
            error_codes=[attachment.error_code or "invalid_input"],
            warnings=[attachment.error_message or f"Image invalide: {attachment.path}"],
        )

    path = Path(attachment.resolved_path)
    if attachment.modality == "image_svg":
        return _extract_svg_evidence(path)
    if attachment.modality == "image_raster":
        provider = vision_provider or LocalOpenCVVisionProvider()
        return _extract_raster_evidence(path, provider)

    return ImageExtractionOutput(
        evidences=[],
        error_codes=["invalid_input"],
        warnings=[f"Modalite image non supportee: {attachment.modality}"],
    )
