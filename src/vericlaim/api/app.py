"""FastAPI REST service for VeriClaim claim triage, form submission, and secure uploads."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, ValidationError

from vericlaim.config import ALLOWED_ALL_EXTENSIONS, Settings
from vericlaim.ingestion import list_available_case_ids, load_claim_by_id
from vericlaim.pipeline import VeriClaimOrchestrator
from vericlaim.schemas import AttachmentSpec, ClaimInput, ClaimProcessingReport, IncidentInput


class ProcessCaseRequest(BaseModel):
    """Request payload for running a built-in synthetic or demo case."""

    claim_id: str


async def _save_validated_uploads(
    files: list[UploadFile] | None,
    tmp_dir: Path,
    max_upload_bytes: int,
) -> list[AttachmentSpec]:
    """Persist multipart uploads safely inside tmp_dir and return AttachmentSpecs."""
    specs: list[AttachmentSpec] = []
    for upload in files or []:
        safe_name = Path(upload.filename or "").name
        if not safe_name or safe_name in {".", ".."}:
            raise HTTPException(status_code=400, detail="Nom de fichier uploade invalide.")
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_ALL_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Extension non autorisee '{ext}' pour '{safe_name}'.",
            )

        content = await upload.read(max_upload_bytes + 1)
        if len(content) > max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Fichier '{safe_name}' depasse la limite de taille autorisee.",
            )

        target = (tmp_dir / safe_name).resolve()
        target.relative_to(tmp_dir.resolve())
        target.write_bytes(content)

        if ext in {".svg", ".png", ".jpg", ".jpeg", ".webp"}:
            kind: str = "image"
        elif ext == ".pdf":
            kind = "pdf"
        elif ext == ".txt":
            kind = "text"
        else:
            kind = "unknown"
        specs.append(AttachmentSpec(type=kind, path=safe_name))  # type: ignore[arg-type]
    return specs


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or Settings()
    orchestrator = VeriClaimOrchestrator(cfg)

    app = FastAPI(
        title="VeriClaim API — Squad ONEX",
        version="0.2.0",
        description="API multimodale d'arbitrage automobile explicable et tracable.",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "llm_provider": orchestrator.llm_provider.name,
            "vision_provider": orchestrator.vision_provider.name,
        }

    @app.get("/cases")
    def list_cases() -> dict[str, list[str]]:
        return {"cases": list_available_case_ids(cfg)}

    @app.post("/claims/process", response_model=ClaimProcessingReport)
    def process_built_in_case(payload: ProcessCaseRequest) -> ClaimProcessingReport:
        try:
            claim, base_dir = load_claim_by_id(payload.claim_id, cfg)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return orchestrator.process_claim(claim, base_dir=base_dir)

    @app.post("/claims/submit-form", response_model=ClaimProcessingReport)
    async def submit_claim_form(
        claim_id: Annotated[str, Form(...)],
        policy_id: Annotated[str, Form(...)],
        incident_date: Annotated[str, Form(...)],
        incident_type: Annotated[str, Form(...)],
        description: Annotated[str, Form(...)],
        estimated_amount_eur: Annotated[float | None, Form()] = None,
        location: Annotated[str | None, Form()] = None,
        files: Annotated[list[UploadFile] | None, File()] = None,
    ) -> ClaimProcessingReport:
        """Process a standard web-form claim submission with uploaded photos & PDFs."""
        with tempfile.TemporaryDirectory(prefix="vericlaim_form_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            specs = await _save_validated_uploads(files, tmp_dir, cfg.max_upload_bytes)
            try:
                claim = ClaimInput(
                    claim_id=claim_id,
                    policy_id=policy_id,
                    incident=IncidentInput(
                        date=incident_date,
                        type=incident_type,
                        location=location,
                        description=description,
                    ),
                    estimated_amount_eur=estimated_amount_eur,
                    attachments=specs,
                    reported_by="policyholder",
                )
            except ValidationError as exc:
                raise HTTPException(status_code=400, detail=f"Formulaire invalide: {exc}") from exc

            return orchestrator.process_claim(
                claim,
                base_dir=tmp_dir,
                allowed_roots=(tmp_dir,),
            )

    @app.post("/claims/upload", response_model=ClaimProcessingReport)
    async def upload_and_process_claim(
        claim_json: Annotated[str, Form(...)],
        files: Annotated[list[UploadFile] | None, File()] = None,
    ) -> ClaimProcessingReport:
        if len(claim_json.encode("utf-8")) > cfg.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Formulaire JSON trop volumineux.")

        try:
            claim_payload = json.loads(claim_json)
            claim = ClaimInput.model_validate(claim_payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise HTTPException(status_code=400, detail=f"claim_json invalide: {exc}") from exc

        with tempfile.TemporaryDirectory(prefix="vericlaim_upload_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            await _save_validated_uploads(files, tmp_dir, cfg.max_upload_bytes)
            return orchestrator.process_claim(
                claim,
                base_dir=tmp_dir,
                allowed_roots=(tmp_dir,),
            )

    return app


app = create_app()
