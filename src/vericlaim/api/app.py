"""FastAPI REST service and AXA VeriClaim Web Portal backend."""

from __future__ import annotations

import base64
import json
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from vericlaim.analysis import ClaimQAAgent, SimilarClaimsFinder
from vericlaim.config import ALLOWED_ALL_EXTENSIONS, Settings
from vericlaim.ingestion import (
    list_available_case_ids,
    load_claim_by_id,
    load_expected_results,
    load_policies_catalog,
)
from vericlaim.pipeline import VeriClaimOrchestrator
from vericlaim.providers import render_annotated_image
from vericlaim.schemas import (
    AttachmentSpec,
    ClaimInput,
    ClaimProcessingReport,
    IncidentInput,
    InlinePolicyInput,
)

_IMAGE_MIME: dict[str, str] = {
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

_PERTURBATION_LABELS: dict[str, str] = {
    "missing_estimate": "Supprimer le devis de réparation (pièce manquante C-03)",
    "backdated_inflated": "Antidater le devis (-10 jours) et gonfler le montant (9 800 €)",
    "corrupted_image": "Fournir une photo PNG corrompue (octets aléatoires)",
}


class ProcessCaseRequest(BaseModel):
    """Request payload for running a built-in synthetic or demo case."""

    claim_id: str


class RuntimeProviderOverride(BaseModel):
    """Optional session-only AI provider override (never persisted to disk)."""

    provider: Literal["local", "gemini", "groq", "ollama", "openai"] | None = None
    model: str | None = None
    api_key: str | None = None


class WebProcessCaseRequest(RuntimeProviderOverride):
    """Rich request payload for processing a built-in case from the AXA Web UI."""

    claim_id: str


class WebPerturbRequest(RuntimeProviderOverride):
    """Request payload for live resilience simulation on CLM-SYN-001."""

    scenario: Literal["missing_estimate", "backdated_inflated", "corrupted_image"]
    base_claim_id: str = "CLM-SYN-001"


class ClaimAskRequest(RuntimeProviderOverride):
    """Natural-language Q&A query grounded strictly on a processed ClaimProcessingReport."""

    question: str = Field(min_length=1, max_length=600)
    report: ClaimProcessingReport


class SimilarClaimsRequest(BaseModel):
    """Find top-K similar reference claims by TF-IDF cosine vector similarity."""

    claim: ClaimInput
    top_k: int = Field(default=3, ge=1, le=10)


def _resolve_orchestrator(
    base_cfg: Settings,
    default_orchestrator: VeriClaimOrchestrator,
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> VeriClaimOrchestrator:
    """Return default orchestrator or build a scoped one with runtime overrides."""
    clean_provider = (provider or "").strip().lower() or None
    clean_model = (model or "").strip() or None
    clean_key = (api_key or "").strip() or None

    if not clean_provider and not clean_model and not clean_key:
        return default_orchestrator

    target_provider = clean_provider or base_cfg.llm_provider
    if target_provider not in {"local", "gemini", "groq", "ollama", "openai"}:
        raise HTTPException(status_code=400, detail=f"Fournisseur IA inconnu : {target_provider}")

    updates: dict[str, Any] = {"llm_provider": target_provider}
    if target_provider == "gemini":
        if clean_key:
            updates["gemini_api_key"] = clean_key
        if clean_model:
            updates["gemini_model"] = clean_model
    elif target_provider == "groq":
        if clean_key:
            updates["groq_api_key"] = clean_key
        if clean_model:
            updates["groq_model"] = clean_model
    elif target_provider == "ollama":
        if clean_model:
            updates["ollama_model"] = clean_model
    elif target_provider == "openai":
        if clean_key:
            updates["llm_api_key"] = clean_key
        if clean_model:
            updates["llm_model"] = clean_model

    scoped_cfg = base_cfg.model_copy(update=updates)
    return VeriClaimOrchestrator(scoped_cfg)


def _extract_media_previews(report: ClaimProcessingReport) -> list[dict[str, Any]]:
    """Build base64 image previews and YOLOv8 annotated overlays for UI rendering."""
    previews: list[dict[str, Any]] = []
    detections_by_source: dict[str, list[dict[str, Any]]] = {}

    for ev in report.evidence_store.evidences:
        if ev.source_type == "image" and ev.attributes.get("detections"):
            src_name = ev.source_ref.split("#", 1)[0]
            detections_by_source[src_name] = list(ev.attributes["detections"])

    for att in report.validated_attachments:
        if not att.is_valid or not att.resolved_path:
            continue
        if att.modality not in {"image_svg", "image_raster"}:
            continue
        img_path = Path(att.resolved_path)
        if not img_path.exists():
            continue
        ext = img_path.suffix.lower()
        mime = _IMAGE_MIME.get(ext)
        if not mime:
            continue

        raw_bytes = img_path.read_bytes()
        b64_raw = base64.b64encode(raw_bytes).decode("ascii")
        item: dict[str, Any] = {
            "filename": img_path.name,
            "modality": att.modality,
            "data_url": f"data:{mime};base64,{b64_raw}",
            "annotated_data_url": None,
            "detections": detections_by_source.get(img_path.name, []),
        }

        if att.modality == "image_raster" and item["detections"]:
            try:
                annotated_bytes = render_annotated_image(img_path, item["detections"])
                b64_ann = base64.b64encode(annotated_bytes).decode("ascii")
                item["annotated_data_url"] = f"data:image/png;base64,{b64_ann}"
            except Exception:
                item["annotated_data_url"] = None

        previews.append(item)

    return previews


def _apply_live_perturbation(
    claim: ClaimInput,
    base_dir: Path,
    scenario: str,
    tmp_dir: Path,
) -> tuple[ClaimInput, Path]:
    """Create a controlled perturbed copy of a claim for resilience verification."""
    if scenario == "missing_estimate":
        filtered = [
            att for att in claim.normalized_attachments() if att.type not in {"pdf", "text"}
        ]
        updated = claim.model_copy(
            update={"attachments": [AttachmentSpec(type=a.type, path=a.path) for a in filtered]}
        )
        return updated, base_dir

    if scenario == "backdated_inflated":
        est_file = tmp_dir / "perturbed-estimate.txt"
        est_file.write_text(
            "DOCUMENT PERTURBE - DEVIS DE REPARATION\n"
            "Reference: DEV-PERT-01\n"
            "Vehicule: modele fictif VC-01\n"
            "Zone: pare-chocs avant\n"
            "Montant total TTC: 1850 EUR\n"
            "Date du devis: 2026-11-07\n",
            encoding="utf-8",
        )
        new_atts: list[AttachmentSpec] = []
        for att in claim.normalized_attachments():
            if att.type in {"pdf", "text"}:
                new_atts.append(AttachmentSpec(type="text", path=est_file.name))
            else:
                src = (base_dir / att.path).resolve()
                dst = tmp_dir / src.name
                dst.write_bytes(src.read_bytes())
                new_atts.append(AttachmentSpec(type=att.type, path=dst.name))
        updated = claim.model_copy(update={"estimated_amount_eur": 9800.0, "attachments": new_atts})
        return updated, tmp_dir

    if scenario == "corrupted_image":
        bad_img = tmp_dir / "corrupted-photo.png"
        bad_img.write_bytes(b"NOT_A_VALID_PNG_HEADER_CORRUPTED_BYTES")
        new_atts = []
        for att in claim.normalized_attachments():
            if att.type == "image":
                new_atts.append(AttachmentSpec(type="image", path=bad_img.name))
            else:
                src = (base_dir / att.path).resolve()
                dst = tmp_dir / src.name
                dst.write_bytes(src.read_bytes())
                new_atts.append(AttachmentSpec(type=att.type, path=dst.name))
        return claim.model_copy(update={"attachments": new_atts}), tmp_dir

    raise HTTPException(status_code=400, detail=f"Scenario inconnu : {scenario}")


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
    """Create and configure the FastAPI application and AXA Web Portal."""
    cfg = settings or Settings()
    orchestrator = VeriClaimOrchestrator(cfg)
    similar_finder = SimilarClaimsFinder(cfg)
    qa_agent = ClaimQAAgent()
    web_dir = Path(__file__).resolve().parent.parent / "web"

    app = FastAPI(
        title="AXA VeriClaim API — Squad ONEX",
        version="1.0.0",
        description="Portail et API multimodale d'arbitrage automobile explicable et tracable.",
    )

    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_web_portal() -> FileResponse:
        index_path = web_dir / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Interface web introuvable.")
        return FileResponse(index_path)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "llm_provider": orchestrator.llm_provider.name,
            "vision_provider": orchestrator.vision_provider.name,
        }

    @app.get("/api/runtime-config")
    def get_runtime_config() -> dict[str, Any]:
        """Expose active non-sensitive runtime configuration for the Web UI."""
        return {
            "default_provider": cfg.llm_provider,
            "active_llm_name": orchestrator.llm_provider.name,
            "active_vision_name": orchestrator.vision_provider.name,
            "yolo_available": cfg.yolo_model_path.exists(),
            "models": {
                "local": "deterministic-cpu",
                "gemini": cfg.gemini_model,
                "groq": cfg.groq_model,
                "ollama": cfg.ollama_model,
                "openai": cfg.llm_model or "gpt-4o-mini",
            },
            "configured_keys": {
                "gemini": bool(cfg.gemini_api_key),
                "groq": bool(cfg.groq_api_key),
                "openai": bool(cfg.llm_api_key),
            },
        }

    @app.get("/api/policies")
    def get_policies_catalog() -> dict[str, Any]:
        """Return available auto insurance policies for the guided form."""
        catalog = load_policies_catalog(cfg.synthetic_dir / "policies.json")
        return {
            "policies": [rec.model_dump(mode="json") for _, rec in sorted(catalog.items())],
        }

    @app.get("/api/cases-catalog")
    def get_cases_catalog() -> dict[str, Any]:
        """Return enriched list of built-in demo and synthetic claim cases."""
        expected_map = load_expected_results(cfg.synthetic_dir / "expected-results.json")
        items: list[dict[str, Any]] = []
        for cid in list_available_case_ids(cfg):
            claim, _ = load_claim_by_id(cid, cfg)
            exp = expected_map.get(cid)
            items.append(
                {
                    "claim_id": cid,
                    "policy_id": claim.resolved_policy_id,
                    "incident_date": claim.incident.date,
                    "incident_type": claim.incident.type,
                    "estimated_amount_eur": claim.estimated_amount_eur,
                    "location": claim.incident.location,
                    "description": claim.incident.description,
                    "attachments_count": len(claim.normalized_attachments()),
                    "expected": exp,
                }
            )
        return {"cases": items}

    @app.get("/api/evaluation")
    def get_evaluation_summary() -> dict[str, Any]:
        """Return reproducible evaluation metrics and available figure charts."""
        summary_path = cfg.results_dir / "evaluation-summary.json"
        if not summary_path.exists():
            raise HTTPException(status_code=404, detail="Resultats d'evaluation indisponibles.")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        figures_dir = cfg.results_dir / "figures"
        figures = sorted(p.name for p in figures_dir.glob("*.png")) if figures_dir.exists() else []
        return {"summary": summary, "figures": figures}

    @app.get("/api/figures/{filename}")
    def get_evaluation_figure(filename: str) -> FileResponse:
        """Serve generated evaluation PNG charts safely without path traversal."""
        safe_name = Path(filename).name
        if safe_name != filename or not safe_name.endswith(".png"):
            raise HTTPException(status_code=400, detail="Nom de figure invalide.")
        figures_dir = (cfg.results_dir / "figures").resolve()
        target = (figures_dir / safe_name).resolve()
        try:
            target.relative_to(figures_dir)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Chemin non autorise.") from exc
        if not target.exists():
            raise HTTPException(status_code=404, detail="Figure introuvable.")
        return FileResponse(target, media_type="image/png")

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

    @app.post("/api/claims/process-case")
    def process_built_in_case_web(payload: WebProcessCaseRequest) -> dict[str, Any]:
        """Process a built-in case and return report, claim, expected ref, and visual media."""
        try:
            claim, base_dir = load_claim_by_id(payload.claim_id, cfg)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        active_orch = _resolve_orchestrator(
            cfg,
            orchestrator,
            provider=payload.provider,
            model=payload.model,
            api_key=payload.api_key,
        )
        report = active_orch.process_claim(claim, base_dir=base_dir)
        expected_map = load_expected_results(cfg.synthetic_dir / "expected-results.json")
        return {
            "report": report.model_dump(mode="json"),
            "claim": claim.model_dump(mode="json"),
            "expected": expected_map.get(payload.claim_id),
            "media": _extract_media_previews(report),
            "similar_claims": [
                m.model_dump(mode="json") for m in similar_finder.find_similar(claim, top_k=3)
            ],
            "active_providers": {
                "llm": active_orch.llm_provider.name,
                "vision": active_orch.vision_provider.name,
            },
        }

    @app.post("/api/claims/perturb")
    def process_perturbation_web(payload: WebPerturbRequest) -> dict[str, Any]:
        """Run a controlled perturbation scenario on a built-in case for resilience demos."""
        try:
            base_claim, base_dir = load_claim_by_id(payload.base_claim_id, cfg)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        active_orch = _resolve_orchestrator(
            cfg,
            orchestrator,
            provider=payload.provider,
            model=payload.model,
            api_key=payload.api_key,
        )
        with tempfile.TemporaryDirectory(prefix="vc_perturb_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            p_claim, p_dir = _apply_live_perturbation(
                base_claim, base_dir, payload.scenario, tmp_dir
            )
            report = active_orch.process_claim(
                p_claim,
                base_dir=p_dir,
                allowed_roots=(p_dir, cfg.data_dir),
            )
            media = _extract_media_previews(report)

        return {
            "scenario": payload.scenario,
            "scenario_label": _PERTURBATION_LABELS[payload.scenario],
            "report": report.model_dump(mode="json"),
            "claim": p_claim.model_dump(mode="json"),
            "expected": None,
            "media": media,
            "similar_claims": [
                m.model_dump(mode="json") for m in similar_finder.find_similar(p_claim, top_k=3)
            ],
            "active_providers": {
                "llm": active_orch.llm_provider.name,
                "vision": active_orch.vision_provider.name,
            },
        }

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

    @app.post("/api/claims/submit-web")
    async def submit_claim_web(
        claim_id: Annotated[str, Form(...)],
        incident_date: Annotated[str, Form(...)],
        incident_type: Annotated[str, Form(...)],
        description: Annotated[str, Form(...)],
        policy_id: Annotated[str | None, Form()] = None,
        custom_policy_json: Annotated[str | None, Form()] = None,
        estimated_amount_eur: Annotated[float | None, Form()] = None,
        location: Annotated[str | None, Form()] = None,
        provider: Annotated[str | None, Form()] = None,
        model: Annotated[str | None, Form()] = None,
        api_key: Annotated[str | None, Form()] = None,
        files: Annotated[list[UploadFile] | None, File()] = None,
    ) -> dict[str, Any]:
        """Rich web-portal claim submission with custom policy support & visual previews."""
        active_orch = _resolve_orchestrator(
            cfg,
            orchestrator,
            provider=provider,
            model=model,
            api_key=api_key,
        )
        custom_policy: InlinePolicyInput | None = None
        if custom_policy_json and custom_policy_json.strip():
            try:
                custom_policy = InlinePolicyInput.model_validate(json.loads(custom_policy_json))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise HTTPException(
                    status_code=400, detail=f"Police personnalisee invalide : {exc}"
                ) from exc

        with tempfile.TemporaryDirectory(prefix="vericlaim_web_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            specs = await _save_validated_uploads(files, tmp_dir, cfg.max_upload_bytes)
            try:
                claim = ClaimInput(
                    claim_id=claim_id.strip() or "CLM-AXA-001",
                    policy_id=None if custom_policy else (policy_id or "POL-SYN-AUTO-001"),
                    policy=custom_policy,
                    incident=IncidentInput(
                        date=incident_date,
                        type=incident_type,
                        location=location.strip() if location else None,
                        description=description.strip(),
                    ),
                    estimated_amount_eur=estimated_amount_eur,
                    attachments=specs,
                    reported_by="policyholder",
                )
            except ValidationError as exc:
                raise HTTPException(status_code=400, detail=f"Formulaire invalide : {exc}") from exc

            report = active_orch.process_claim(
                claim,
                base_dir=tmp_dir,
                allowed_roots=(tmp_dir,),
            )
            media = _extract_media_previews(report)

        return {
            "report": report.model_dump(mode="json"),
            "claim": claim.model_dump(mode="json"),
            "expected": None,
            "media": media,
            "similar_claims": [
                m.model_dump(mode="json") for m in similar_finder.find_similar(claim, top_k=3)
            ],
            "active_providers": {
                "llm": active_orch.llm_provider.name,
                "vision": active_orch.vision_provider.name,
            },
        }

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

    @app.post("/api/claims/upload-web")
    async def upload_and_process_claim_web(
        claim_json: Annotated[str, Form(...)],
        provider: Annotated[str | None, Form()] = None,
        model: Annotated[str | None, Form()] = None,
        api_key: Annotated[str | None, Form()] = None,
        files: Annotated[list[UploadFile] | None, File()] = None,
    ) -> dict[str, Any]:
        """Rich JSON-upload claim processing for the Web UI modal."""
        if len(claim_json.encode("utf-8")) > cfg.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Formulaire JSON trop volumineux.")

        try:
            claim_payload = json.loads(claim_json)
            claim = ClaimInput.model_validate(claim_payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise HTTPException(status_code=400, detail=f"claim_json invalide : {exc}") from exc

        active_orch = _resolve_orchestrator(
            cfg,
            orchestrator,
            provider=provider,
            model=model,
            api_key=api_key,
        )
        with tempfile.TemporaryDirectory(prefix="vericlaim_upload_web_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            await _save_validated_uploads(files, tmp_dir, cfg.max_upload_bytes)
            report = active_orch.process_claim(
                claim,
                base_dir=tmp_dir,
                allowed_roots=(tmp_dir,),
            )
            media = _extract_media_previews(report)

        return {
            "report": report.model_dump(mode="json"),
            "claim": claim.model_dump(mode="json"),
            "expected": None,
            "media": media,
            "similar_claims": [
                m.model_dump(mode="json") for m in similar_finder.find_similar(claim, top_k=3)
            ],
            "active_providers": {
                "llm": active_orch.llm_provider.name,
                "vision": active_orch.vision_provider.name,
            },
        }

    @app.post("/api/claims/similar")
    def find_similar_claims(payload: SimilarClaimsRequest) -> dict[str, Any]:
        """Return top-K similar reference claims using TF-IDF vector cosine similarity."""
        matches = similar_finder.find_similar(payload.claim, top_k=payload.top_k)
        return {"similar_claims": [m.model_dump(mode="json") for m in matches]}

    @app.post("/api/claims/ask")
    def ask_claim_assistant(payload: ClaimAskRequest) -> dict[str, Any]:
        """Answer a natural-language question strictly grounded on EvidenceStore."""
        active_orch = _resolve_orchestrator(
            cfg,
            orchestrator,
            provider=payload.provider,
            model=payload.model,
            api_key=payload.api_key,
        )
        try:
            qa_resp = qa_agent.ask(
                report=payload.report,
                question=payload.question,
                llm_provider=active_orch.llm_provider,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return qa_resp.model_dump(mode="json")

    return app


app = create_app()
