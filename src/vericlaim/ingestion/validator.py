"""Input validation for incoming claims and all attached files."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from vericlaim.config import Settings
from vericlaim.ingestion.classifier import classify_attachment, classify_claim_domain
from vericlaim.schemas import ClaimInput, PipelineErrorCode, ValidatedAttachment
from vericlaim.security import safe_resolve_path, validate_file_security


@dataclass
class ClaimValidationResult:
    """Outcome of validating a claim form and its attachments."""

    is_valid: bool
    error_codes: list[PipelineErrorCode]
    messages: list[str]
    validated_attachments: list[ValidatedAttachment]


def validate_claim_input(
    claim: ClaimInput,
    base_dir: Path,
    settings: Settings,
    allowed_roots: tuple[Path, ...] | None = None,
) -> ClaimValidationResult:
    """Validate incoming claim structure, dates, domain, and attachment security."""
    error_codes: list[PipelineErrorCode] = []
    messages: list[str] = []
    validated_attachments: list[ValidatedAttachment] = []

    domain_ok, domain_val = classify_claim_domain(claim.domain)
    if not domain_ok:
        error_codes.append("invalid_input")
        messages.append(f"Domaine non supporte '{domain_val}' (seul 'auto' est pris en charge).")

    try:
        date.fromisoformat(claim.incident.date)
    except ValueError:
        error_codes.append("invalid_input")
        messages.append(f"Date d'incident invalide (ISO attendu): '{claim.incident.date}'.")

    if not claim.incident.description.strip():
        error_codes.append("invalid_input")
        messages.append("Description de l'incident manquante.")

    roots = allowed_roots or (base_dir, settings.data_dir)
    for spec in claim.normalized_attachments():
        try:
            resolved = safe_resolve_path(base_dir, spec.path, allowed_roots=roots)
        except ValueError as exc:
            error_codes.append("invalid_input")
            messages.append(str(exc))
            validated_attachments.append(
                ValidatedAttachment(
                    path=spec.path,
                    resolved_path=None,
                    modality="unsupported",
                    is_valid=False,
                    error_code="invalid_input",
                    error_message=str(exc),
                )
            )
            continue

        sec_result = validate_file_security(resolved, max_bytes=settings.max_upload_bytes)
        modality = classify_attachment(resolved)
        if not sec_result.is_valid:
            err_code: PipelineErrorCode = (
                "low_quality" if sec_result.error_code == "low_quality" else "invalid_input"
            )
            if err_code not in error_codes:
                error_codes.append(err_code)
            if sec_result.reason:
                messages.append(sec_result.reason)
            validated_attachments.append(
                ValidatedAttachment(
                    path=spec.path,
                    resolved_path=str(resolved),
                    modality=modality,
                    is_valid=False,
                    size_bytes=sec_result.size_bytes,
                    error_code=err_code,
                    error_message=sec_result.reason,
                )
            )
            continue

        if modality == "unsupported":
            if "invalid_input" not in error_codes:
                error_codes.append("invalid_input")
            msg = f"Modalite non supportee pour '{spec.path}'."
            messages.append(msg)
            validated_attachments.append(
                ValidatedAttachment(
                    path=spec.path,
                    resolved_path=str(resolved),
                    modality="unsupported",
                    is_valid=False,
                    size_bytes=sec_result.size_bytes,
                    error_code="invalid_input",
                    error_message=msg,
                )
            )
            continue

        validated_attachments.append(
            ValidatedAttachment(
                path=spec.path,
                resolved_path=str(resolved),
                modality=modality,
                is_valid=True,
                size_bytes=sec_result.size_bytes,
            )
        )

    is_valid = "invalid_input" not in error_codes
    return ClaimValidationResult(
        is_valid=is_valid,
        error_codes=error_codes,
        messages=messages,
        validated_attachments=validated_attachments,
    )
