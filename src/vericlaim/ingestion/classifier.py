"""Deterministic modality classification for incoming claims and attachments."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

ModalityKind = Literal["image_svg", "image_raster", "document_pdf", "document_text", "unsupported"]


def classify_claim_domain(domain: str) -> tuple[bool, str]:
    """Verify whether the incoming claim belongs to the supported 'auto' domain."""
    normalized = domain.strip().lower()
    if normalized == "auto":
        return True, "auto"
    return False, normalized


def classify_attachment(path: Path) -> ModalityKind:
    """Classify an attachment deterministically by validated extension."""
    ext = path.suffix.lower()
    if ext == ".svg":
        return "image_svg"
    if ext in {".png", ".jpg", ".jpeg", ".webp"}:
        return "image_raster"
    if ext == ".pdf":
        return "document_pdf"
    if ext == ".txt":
        return "document_text"
    return "unsupported"
