"""Deterministic CPU-only local providers (zero external dependencies or API costs)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeVar

import cv2
import numpy as np
from pydantic import BaseModel

from vericlaim.providers.base import LLMProvider, VisionProvider

TModel = TypeVar("TModel", bound=BaseModel)


class LocalDeterministicLLMProvider(LLMProvider):
    """Deterministic fallback provider used when no external LLM credentials are configured."""

    name = "local_deterministic"

    def is_available(self) -> bool:
        return True

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        raise NotImplementedError(
            "LocalDeterministicLLMProvider n'effectue pas de generation libre ; "
            "les regles deterministes et TF-IDF locales sont utilisees directement."
        )

    def draft_letter(self, context: dict[str, Any]) -> str:
        claim_id = context["claim_id"]
        decision = context["decision"]
        route = context["route"]
        eligible_amount = context.get("eligible_amount_eur")
        deductible = context.get("deductible_eur")
        citations = ", ".join(context.get("citations", []))
        explanation = context.get("explanation", "")

        if decision == "covered":
            return (
                f"Objet : Decision d'indemnisation — Dossier {claim_id}\n\n"
                "Madame, Monsieur,\n\n"
                f"Suite a l'examen de votre dossier de sinistre {claim_id}, nous avons le "
                "plaisir de vous informer que la garantie collision est applicable.\n"
                f"Le montant indemnise apres application de la franchise contractuelle "
                f"({deductible:.0f} EUR) s'eleve a {eligible_amount:.0f} EUR.\n\n"
                f"Motif synthetique : {explanation}\n"
                f"References verifiees : {citations}.\n\n"
                "Cordialement,\nService Indemnisation Automobile — VeriClaim Mutual (prototype)"
            )

        if decision == "not_covered":
            return (
                f"Objet : Notification de non-prise en charge — Dossier {claim_id}\n\n"
                "Madame, Monsieur,\n\n"
                f"Apres analyse des elements transmis pour le dossier {claim_id}, "
                "nous ne pouvons pas retenir la prise en charge au titre des "
                "garanties souscrites.\n\n"
                f"Motif : {explanation}\n"
                f"References contractuelles et preuves : {citations}.\n\n"
                "Vous disposez de la faculte de contacter votre conseiller pour toute "
                "precision complementaire.\n\n"
                "Cordialement,\nService Indemnisation Automobile — VeriClaim Mutual (prototype)"
            )

        if route == "fraud_review":
            return (
                f"Objet : Examen complementaire de votre dossier — Dossier {claim_id}\n\n"
                "Madame, Monsieur,\n\n"
                f"Votre dossier de sinistre {claim_id} necessite une verification approfondie "
                "par un gestionnaire specialise afin de clarifier certains elements du dossier.\n"
                "Cette orientation vers une revue humaine ne constitue en aucun cas une "
                "conclusion definitive.\n\n"
                f"Elements a verifier : {explanation}\n"
                f"References : {citations}.\n\n"
                "Cordialement,\nService Indemnisation Automobile — VeriClaim Mutual (prototype)"
            )

        return (
            f"Objet : Demande de pieces ou verification humaine — Dossier {claim_id}\n\n"
            "Madame, Monsieur,\n\n"
            f"Votre dossier de sinistre {claim_id} a ete transmis a un gestionnaire pour "
            "revue humaine car des pieces justificatives ou precisions sont necessaires "
            "avant toute decision definitive.\n\n"
            f"Detail : {explanation}\n"
            f"References : {citations}.\n\n"
            "Cordialement,\nService Indemnisation Automobile — VeriClaim Mutual (prototype)"
        )


class LocalOpenCVVisionProvider(VisionProvider):
    """Local OpenCV heuristic analyzer for raster images (explicitly documents limitations)."""

    name = "local_opencv_heuristic"

    def is_available(self) -> bool:
        return True

    def analyze_image(self, image_path: Path) -> dict[str, Any]:
        """Compute edge-density and red/rust color-anomaly features on a raster image."""
        raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
        image = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Impossible de decoder l'image matricielle: {image_path.name}")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 180)
        edge_density = float(np.mean(edges > 0))

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lower_red_1 = np.array([0, 70, 50])
        upper_red_1 = np.array([10, 255, 255])
        lower_red_2 = np.array([170, 70, 50])
        upper_red_2 = np.array([180, 255, 255])
        red_mask = cv2.inRange(hsv, lower_red_1, upper_red_1) | cv2.inRange(
            hsv, lower_red_2, upper_red_2
        )
        red_anomaly_ratio = float(np.mean(red_mask > 0))

        # Local CV heuristics cannot reliably name vehicle parts without a trained detector
        if red_anomaly_ratio > 0.03 or edge_density > 0.14:
            severity = "moderate"
            confidence = 0.72
        elif edge_density > 0.06:
            severity = "minor"
            confidence = 0.62
        else:
            severity = "none"
            confidence = 0.68

        return {
            "zone": "zone non localisee (heuristique OpenCV locale)",
            "severity": severity,
            "confidence": confidence,
            "edge_density": round(edge_density, 4),
            "anomaly_ratio": round(red_anomaly_ratio, 4),
            "capability_note": (
                "Analyse matricielle locale OpenCV (densite de contours et contraste). "
                "Sans modele VehiDE/YOLO ou VLM configure, la localisation exacte de piece "
                "n'est pas garantie."
            ),
        }
