"""FastAPI REST service for VeriClaim claim triage and upload processing."""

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
from vericlaim.schemas import ClaimInput, ClaimProcessingReport


class ProcessCaseRequest(BaseModel):
    """Request payload for running a built-in synthetic or demo case."""

    claim_id: str


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or Settings()
    orchestrator = VeriClaimOrchestrator(cfg)

    app = FastAPI(
        title="VeriClaim API — Squad ONEX",
        version="0.1.0",
        description="API d'arbitrage automobile explicable et tracable (HackShield E2 2026).",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "provider": orchestrator.llm_provider.name}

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

                content = await upload.read(cfg.max_upload_bytes + 1)
                if len(content) > cfg.max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Fichier '{safe_name}' depasse la limite de taille autorisee.",
                    )

                target = (tmp_dir / safe_name).resolve()
                target.relative_to(tmp_dir.resolve())
                target.write_bytes(content)

            return orchestrator.process_claim(
                claim,
                base_dir=tmp_dir,
                allowed_roots=(tmp_dir,),
            )

    return app


app = create_app()
