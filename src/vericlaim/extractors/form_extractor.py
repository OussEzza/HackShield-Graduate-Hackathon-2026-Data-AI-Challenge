"""Structured claim form extractor."""

from __future__ import annotations

from vericlaim.schemas import ClaimInput, EvidenceItem

_ZONE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("rear", ("rear", "arriere", "coffre", "trunk")),
    ("left_side", ("lateral", "gauche", "left", "portiere", "door", "aile")),
    ("front", ("front", "avant", "pare-chocs avant", "bumper", "capot", "hood")),
)

_SEVERITY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("major", ("major", "majeur", "severe", "grave", "important", "total")),
    ("minor", ("low speed", "leger", "minor", "petit", "eraflure", "rayure")),
    ("moderate", ("choc", "impact", "collision", "modere", "moderate")),
)


def infer_declared_zone(text: str) -> str:
    """Infer normalized damage zone from claim incident description."""
    lowered = text.lower()
    for zone, keywords in _ZONE_KEYWORDS:
        if any(kw in lowered for kw in keywords):
            return zone
    return "unspecified"


def infer_declared_severity(text: str, amount_eur: float | None) -> str:
    """Infer declared damage severity from description and declared amount."""
    lowered = text.lower()
    for severity, keywords in _SEVERITY_KEYWORDS:
        if any(kw in lowered for kw in keywords):
            if severity == "minor" and amount_eur is not None and amount_eur >= 3000:
                return "moderate"
            return severity
    if amount_eur is not None:
        if amount_eur >= 5000:
            return "major"
        if amount_eur >= 1000:
            return "moderate"
    return "unspecified"


def infer_incident_type(claim: ClaimInput) -> str:
    """Normalize incident type from explicit field or description keywords."""
    if claim.incident.type:
        return claim.incident.type.strip().lower()
    desc = claim.incident.description.lower()
    if any(kw in desc for kw in ("engine", "moteur", "mechanical", "panne")):
        return "mechanical_failure"
    if any(kw in desc for kw in ("collision", "choc", "impact", "stationnement", "parking")):
        return "collision"
    return "unspecified"


def extract_form_evidences(claim: ClaimInput) -> list[EvidenceItem]:
    """Extract traceable EvidenceItems from the structured claim form."""
    incident_type = infer_incident_type(claim)
    declared_amount = claim.resolved_estimated_amount_eur
    declared_zone = infer_declared_zone(claim.incident.description)
    declared_severity = infer_declared_severity(claim.incident.description, declared_amount)

    items: list[EvidenceItem] = [
        EvidenceItem(
            evidence_id="ev-form-incident-date",
            source_type="form",
            source_ref="claim.json#/incident/date",
            claim=f"La date du sinistre declaree est le {claim.incident.date}.",
            confidence=1.0,
            attributes={"incident_date": claim.incident.date},
        ),
        EvidenceItem(
            evidence_id="ev-form-incident-type",
            source_type="form",
            source_ref=(
                "claim.json#/incident/type"
                if claim.incident.type
                else "claim.json#/incident/description"
            ),
            claim=(
                f"La nature du sinistre declaree est '{incident_type}' : "
                f"{claim.incident.description}"
            ),
            confidence=0.98 if claim.incident.type else 0.88,
            attributes={
                "incident_type": incident_type,
                "description": claim.incident.description,
                "declared_zone": declared_zone,
                "declared_severity": declared_severity,
                "overnight_flag": "overnight" in claim.incident.description.lower()
                or "nuit" in claim.incident.description.lower(),
            },
        ),
    ]

    if declared_amount is not None:
        source_field = (
            "claim.json#/estimated_amount_eur"
            if claim.estimated_amount_eur is not None
            else "claim.json#/incident/estimated_amount_eur"
        )
        items.append(
            EvidenceItem(
                evidence_id="ev-form-declared-amount",
                source_type="form",
                source_ref=source_field,
                claim=f"Le montant estime declare par l'assure est de {declared_amount:.0f} EUR.",
                confidence=1.0,
                attributes={"declared_amount_eur": declared_amount},
            )
        )

    if claim.incident.location:
        items.append(
            EvidenceItem(
                evidence_id="ev-form-incident-location",
                source_type="form",
                source_ref="claim.json#/incident/location",
                claim=f"Lieu declare du sinistre : {claim.incident.location}.",
                confidence=1.0,
                attributes={"location": claim.incident.location},
            )
        )

    return items
