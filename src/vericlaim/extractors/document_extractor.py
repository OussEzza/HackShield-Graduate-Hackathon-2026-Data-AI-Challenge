"""PDF and text repair-estimate document extractor."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pdfplumber

from vericlaim.schemas import EvidenceItem, PipelineErrorCode, ValidatedAttachment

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


def extract_document_evidences(attachment: ValidatedAttachment) -> DocumentExtractionOutput:
    """Extract traceable repair-estimate fields from a validated PDF or TXT attachment."""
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

    if err or not text.strip():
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

    amount_val: float | None = None
    for pattern in _AMOUNT_PATTERNS:
        match = pattern.search(text)
        if match:
            amount_val = _parse_amount(match.group(1))
            if amount_val is not None:
                break

    if amount_val is not None:
        evidences.append(
            EvidenceItem(
                evidence_id="ev-pdf-estimate-amount",
                source_type="pdf",
                source_ref=f"{path.name}#Montant total TTC",
                claim=f"Le devis de reparation indique un montant de {amount_val:.0f} EUR TTC.",
                confidence=0.98 if attachment.modality == "document_text" else 0.94,
                attributes={"amount_eur": amount_val, "page_count": page_count},
            )
        )
    else:
        warnings.append(f"Montant total TTC introuvable dans '{path.name}'.")

    date_match = _DATE_PATTERN.search(text)
    if date_match:
        raw_date = date_match.group(1)
        try:
            date.fromisoformat(raw_date)
            evidences.append(
                EvidenceItem(
                    evidence_id="ev-pdf-estimate-date",
                    source_type="pdf",
                    source_ref=f"{path.name}#Date du devis",
                    claim=f"La date figurant sur le devis de reparation est le {raw_date}.",
                    confidence=0.97,
                    attributes={"estimate_date": raw_date},
                )
            )
        except ValueError:
            warnings.append(f"Date du devis invalide '{raw_date}' dans '{path.name}'.")

    zone_match = _ZONE_PATTERN.search(text)
    if zone_match:
        zone_raw = zone_match.group(1).strip()
        evidences.append(
            EvidenceItem(
                evidence_id="ev-pdf-estimate-zone",
                source_type="pdf",
                source_ref=f"{path.name}#Zone",
                claim=f"Le devis mentionne la zone de reparation : {zone_raw}.",
                confidence=0.95,
                attributes={"zone_text": zone_raw, "zone_code": _infer_zone_code(zone_raw)},
            )
        )

    ref_match = _REF_PATTERN.search(text)
    if ref_match:
        ref_val = ref_match.group(1).strip()
        vehicle_match = _VEHICLE_PATTERN.search(text)
        vehicle_val = vehicle_match.group(1).strip() if vehicle_match else None
        evidences.append(
            EvidenceItem(
                evidence_id="ev-pdf-estimate-ref",
                source_type="pdf",
                source_ref=f"{path.name}#Reference",
                claim=f"Devis reference {ref_val} extrait du document {path.name}.",
                confidence=0.96,
                attributes={"reference": ref_val, "vehicle": vehicle_val},
            )
        )

    error_codes: list[PipelineErrorCode] = []
    if not evidences:
        error_codes.append("extraction_failed")
        warnings.append(f"Aucun champ exploitable extrait du document '{path.name}'.")

    return DocumentExtractionOutput(
        evidences=evidences,
        error_codes=error_codes,
        warnings=warnings,
        raw_text_preview=text[:400],
    )
