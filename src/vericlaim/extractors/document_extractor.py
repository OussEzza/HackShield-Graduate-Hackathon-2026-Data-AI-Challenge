"""PDF and text repair-estimate document extractor."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pdfplumber

from vericlaim.providers.base import ProviderOutputValidationError, ProviderUnavailableError
from vericlaim.schemas import EvidenceItem, PipelineErrorCode, ValidatedAttachment

logger = logging.getLogger("vericlaim.extractors.document")

_AMOUNT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)montant\s+total(?:\s+ttc)?\s*[:\-]\s*([0-9][0-9\s.,]*)\s*(?:eur|euros|€)?"),
    re.compile(r"(?i)total(?:\s+ttc)?\s*[:\-]\s*([0-9][0-9\s.,]*)\s*(?:eur|euros|€)"),
    re.compile(r"([0-9][0-9\s.,]*)\s*(?:EUR|euros|€)"),
)
_DATE_PATTERN = re.compile(r"(?i)(?:date(?:\s+du\s+devis)?)\s*[:\-]\s*(\d{4}-\d{2}-\d{2})")
_REF_PATTERN = re.compile(r"(?i)(?:reference|ref)\s*[:\-]\s*([A-Za-z0-9_-]+)")
_ZONE_PATTERN = re.compile(r"(?i)(?:zone|piece)\s*[:\-]\s*(.+)")
_VEHICLE_PATTERN = re.compile(r"(?i)(?:vehicule|vehicle)\s*[:\-]\s*(.+)")


@dataclass
class DocumentExtractionOutput:
    """Result returned by document extraction including any error codes."""

    evidences: list[EvidenceItem]
    error_codes: list[PipelineErrorCode]
    warnings: list[str]
    raw_text_preview: str | None = None


def _parse_amount(raw: str) -> float | None:
    cleaned = raw.strip().replace(" ", "").replace("\u00a0", "")
    if "," in cleaned and "." in cleaned:
        cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        cleaned = cleaned.replace(",", ".")
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return value if value >= 0 else None


def _read_document_text(path: Path, modality: str) -> tuple[str, int, str | None]:
    """Read text from PDF (via pdfplumber) or UTF-8 text file."""
    if modality == "document_text":
        return path.read_text(encoding="utf-8"), 1, None

    if modality == "document_pdf":
        pages_text: list[str] = []
        with pdfplumber.open(path) as pdf:
            page_count = len(pdf.pages)
            for idx, page in enumerate(pdf.pages, start=1):
                extracted = page.extract_text() or ""
                if extracted.strip():
                    pages_text.append(f"[Page {idx}]\n{extracted}")
        return "\n".join(pages_text), page_count, None

    return "", 0, f"Modalite documentaire non supportee: {modality}"


def _infer_zone_code(zone_text: str) -> str:
    lowered = zone_text.lower()
    if any(k in lowered for k in ("arriere", "rear", "coffre")):
        return "rear"
    if any(k in lowered for k in ("gauche", "lateral", "portiere", "left")):
        return "left_side"
    if any(k in lowered for k in ("avant", "pare-chocs avant", "front", "capot")):
        return "front"
    return "unspecified"


def extract_document_evidences(
    attachment: ValidatedAttachment,
    llm_provider: Any | None = None,
) -> DocumentExtractionOutput:
    """Extract repair-estimate fields from a PDF/TXT via pdfplumber and optional Multimodal AI."""
    if not attachment.is_valid or not attachment.resolved_path:
        return DocumentExtractionOutput(
            evidences=[],
            error_codes=[attachment.error_code or "invalid_input"],
            warnings=[attachment.error_message or f"Document invalide: {attachment.path}"],
        )

    path = Path(attachment.resolved_path)
    try:
        text, page_count, err = _read_document_text(path, attachment.modality)
    except Exception as exc:
        return DocumentExtractionOutput(
            evidences=[],
            error_codes=["extraction_failed"],
            warnings=[f"Echec de lecture du document '{path.name}': {exc}"],
        )

    has_multimodal_doc = (
        llm_provider is not None
        and hasattr(llm_provider, "extract_document")
        and llm_provider.is_available()
    )

    if (err or not text.strip()) and not has_multimodal_doc:
        return DocumentExtractionOutput(
            evidences=[],
            error_codes=["low_quality"],
            warnings=[
                err
                or f"Document '{path.name}' vide ou sans texte extractible (PDF scanne sans OCR)."
            ],
        )

    evidences: list[EvidenceItem] = []
    warnings: list[str] = []
    error_codes: list[PipelineErrorCode] = []

    amount_val: float | None = None
    for pattern in _AMOUNT_PATTERNS:
        match = pattern.search(text)
        if match:
            amount_val = _parse_amount(match.group(1))
            if amount_val is not None:
                break

    date_match = _DATE_PATTERN.search(text)
    raw_date = date_match.group(1) if date_match else None
    zone_match = _ZONE_PATTERN.search(text)
    zone_raw = zone_match.group(1).strip() if zone_match else None
    ref_match = _REF_PATTERN.search(text)
    ref_val = ref_match.group(1).strip() if ref_match else None
    vehicle_match = _VEHICLE_PATTERN.search(text)
    vehicle_val = vehicle_match.group(1).strip() if vehicle_match else None
    extraction_mode = "local_regex"

    # Invoke real multimodal Document AI when PDF is scanned or local regex misses core fields
    if has_multimodal_doc and (amount_val is None or raw_date is None):
        try:
            ai_doc = llm_provider.extract_document(path)
            extraction_mode = f"{llm_provider.name}_document_ai"
            if amount_val is None and ai_doc.amount_eur is not None:
                amount_val = float(ai_doc.amount_eur)
            if raw_date is None and ai_doc.estimate_date:
                raw_date = ai_doc.estimate_date
            if zone_raw is None and ai_doc.zone_text:
                zone_raw = ai_doc.zone_text
            if ref_val is None and ai_doc.reference:
                ref_val = ai_doc.reference
            if vehicle_val is None and ai_doc.vehicle:
                vehicle_val = ai_doc.vehicle
        except (ProviderUnavailableError, ProviderOutputValidationError) as exc:
            logger.warning("Extraction documentaire IA echouee sur '%s': %s", path.name, exc)
            warnings.append(str(exc))
            if not text.strip():
                error_codes.append("extraction_failed")

    if amount_val is not None:
        evidences.append(
            EvidenceItem(
                evidence_id="ev-pdf-estimate-amount",
                source_type="pdf",
                source_ref=f"{path.name}#Montant total TTC",
                claim=f"Le devis de reparation indique un montant de {amount_val:.0f} EUR TTC.",
                confidence=0.98 if attachment.modality == "document_text" else 0.94,
                attributes={
                    "amount_eur": amount_val,
                    "page_count": page_count,
                    "extraction_mode": extraction_mode,
                },
            )
        )
    else:
        warnings.append(f"Montant total TTC introuvable dans '{path.name}'.")

    if raw_date:
        try:
            date.fromisoformat(raw_date)
            evidences.append(
                EvidenceItem(
                    evidence_id="ev-pdf-estimate-date",
                    source_type="pdf",
                    source_ref=f"{path.name}#Date du devis",
                    claim=f"La date figurant sur le devis de reparation est le {raw_date}.",
                    confidence=0.97,
                    attributes={"estimate_date": raw_date, "extraction_mode": extraction_mode},
                )
            )
        except ValueError:
            warnings.append(f"Date du devis invalide '{raw_date}' dans '{path.name}'.")

    if zone_raw:
        evidences.append(
            EvidenceItem(
                evidence_id="ev-pdf-estimate-zone",
                source_type="pdf",
                source_ref=f"{path.name}#Zone",
                claim=f"Le devis mentionne la zone de reparation : {zone_raw}.",
                confidence=0.95,
                attributes={
                    "zone_text": zone_raw,
                    "zone_code": _infer_zone_code(zone_raw),
                    "extraction_mode": extraction_mode,
                },
            )
        )

    if ref_val:
        evidences.append(
            EvidenceItem(
                evidence_id="ev-pdf-estimate-ref",
                source_type="pdf",
                source_ref=f"{path.name}#Reference",
                claim=f"Devis reference {ref_val} extrait du document {path.name}.",
                confidence=0.96,
                attributes={
                    "reference": ref_val,
                    "vehicle": vehicle_val,
                    "extraction_mode": extraction_mode,
                },
            )
        )

    if not evidences and "extraction_failed" not in error_codes:
        error_codes.append("extraction_failed")
        warnings.append(f"Aucun champ exploitable extrait du document '{path.name}'.")

    return DocumentExtractionOutput(
        evidences=evidences,
        error_codes=error_codes,
        warnings=warnings,
        raw_text_preview=text[:400],
    )
