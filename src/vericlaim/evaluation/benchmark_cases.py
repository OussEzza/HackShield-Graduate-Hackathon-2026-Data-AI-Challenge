"""Independent synthetic holdout & perturbation case generators for VeriClaim evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from vericlaim.schemas import AttachmentSpec, ClaimInput, IncidentInput


@dataclass(frozen=True)
class BenchmarkCase:
    """Labeled synthetic case used for reproducible evaluation."""

    claim: ClaimInput
    base_dir: Path
    expected_coverage_decision: str
    expected_route: str
    expected_fraud_positive: bool
    expected_required_citations: list[str]
    expected_eligible_amount_eur: float | None = None
    expected_incident_date: str | None = None
    expected_estimate_amount_eur: float | None = None
    category: str = "holdout"
    notes: str = ""


def create_pdf_estimate(
    target_path: Path,
    ref: str,
    vehicle: str,
    zone: str,
    amount_eur: float,
    quote_date: str,
) -> None:
    """Create a real, readable multi-line PDF repair estimate."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=14)
    pdf.cell(
        0,
        10,
        "DOCUMENT SYNTHETIQUE - DEVIS DE REPARATION",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", size=11)
    for line in (
        f"Reference: {ref}",
        f"Vehicule: {vehicle}",
        f"Zone: {zone}",
        f"Montant total TTC: {amount_eur:.0f} EUR",
        f"Date du devis: {quote_date}",
    ):
        pdf.cell(0, 8, line, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.output(str(target_path))


def create_raster_vehicle_photo(
    target_path: Path,
    damaged: bool = True,
    blurry: bool = False,
    dark: bool = False,
    width: int = 480,
    height: int = 320,
) -> None:
    """Create a synthetic raster PNG vehicle test image for OpenCV pipeline testing."""
    img = np.full((height, width, 3), 215, dtype=np.uint8)
    # Draw stylized vehicle body with crisp edges for Laplacian variance
    cv2.rectangle(img, (60, 110), (420, 240), (60, 80, 105), 3)
    cv2.rectangle(img, (110, 75), (360, 110), (95, 130, 160), -1)
    cv2.circle(img, (140, 245), 34, (30, 35, 40), -1)
    cv2.circle(img, (345, 245), 34, (30, 35, 40), -1)

    # Add grid texture so undamaged images still pass sharpness checks
    for x in range(80, 400, 32):
        cv2.line(img, (x, 120), (x, 230), (185, 190, 195), 1)

    if damaged:
        # High-contrast red/dark dent & scratch region
        cv2.rectangle(img, (170, 135), (275, 215), (40, 40, 210), -1)
        cv2.line(img, (175, 145), (268, 205), (255, 255, 255), 3)
        cv2.line(img, (185, 205), (260, 145), (255, 255, 255), 3)

    if blurry:
        img = cv2.GaussianBlur(img, (35, 35), 15.0)
    if dark:
        img = (img * 0.04).astype(np.uint8)

    success, encoded = cv2.imencode(".png", img)
    if not success:
        raise RuntimeError(f"Echec d'encodage PNG pour {target_path}")
    target_path.write_bytes(encoded.tobytes())


def build_holdout_suite(workspace: Path) -> list[BenchmarkCase]:
    """Generate 12 independent synthetic holdout cases (real PDFs + raster PNGs)."""
    workspace.mkdir(parents=True, exist_ok=True)
    cases: list[BenchmarkCase] = []

    # Shared clean raster photos
    left_dmg = workspace / "left-side-damage.png"
    front_dmg = workspace / "front-bumper-damage.png"
    rear_dmg = workspace / "rear-damage.png"
    clear_img = workspace / "front-bumper-clear.png"
    create_raster_vehicle_photo(left_dmg, damaged=True)
    create_raster_vehicle_photo(front_dmg, damaged=True)
    create_raster_vehicle_photo(rear_dmg, damaged=True)
    create_raster_vehicle_photo(clear_img, damaged=False)

    # 1-4: Covered collisions
    covered_specs = [
        (
            "CLM-HLD-001",
            "POL-SYN-AUTO-001",
            "2026-03-14",
            "2026-03-15",
            "Choc lateral gauche en stationnement.",
            "aile avant gauche",
            1400.0,
            1400.0,
            300.0,
            left_dmg,
        ),
        (
            "CLM-HLD-002",
            "POL-SYN-AUTO-002",
            "2026-05-02",
            "2026-05-03",
            "Impact front pare-chocs avant sur borne.",
            "pare-chocs avant",
            2300.0,
            2300.0,
            500.0,
            front_dmg,
        ),
        (
            "CLM-HLD-003",
            "POL-SYN-AUTO-003",
            "2026-08-19",
            "2026-08-20",
            "Choc arriere a faible allure.",
            "pare-chocs arriere",
            1950.0,
            1950.0,
            750.0,
            rear_dmg,
        ),
        (
            "CLM-HLD-004",
            "POL-SYN-AUTO-001",
            "2026-10-08",
            "2026-10-09",
            "Collision portiere avant gauche.",
            "portiere avant gauche",
            2600.0,
            2500.0,
            300.0,
            left_dmg,
        ),
    ]
    for cid, pid, inc_d, q_d, desc, zone, decl_amt, est_amt, ded, img_path in covered_specs:
        pdf_path = workspace / f"{cid}_estimate.pdf"
        create_pdf_estimate(pdf_path, f"DEV-{cid}", "Modele HLD", zone, est_amt, q_d)
        cases.append(
            BenchmarkCase(
                claim=ClaimInput(
                    claim_id=cid,
                    policy_id=pid,
                    incident=IncidentInput(date=inc_d, type="collision", description=desc),
                    estimated_amount_eur=decl_amt,
                    attachments=[
                        AttachmentSpec(type="image", path=img_path.name),
                        AttachmentSpec(type="pdf", path=pdf_path.name),
                    ],
                ),
                base_dir=workspace,
                expected_coverage_decision="covered",
                expected_route="automatic",
                expected_fraud_positive=False,
                expected_required_citations=["C-01", "C-05"],
                expected_eligible_amount_eur=est_amt - ded,
                expected_incident_date=inc_d,
                expected_estimate_amount_eur=est_amt,
            )
        )

    # 5-7: Excluded perils (not_covered, automatic)
    excluded_specs = [
        (
            "CLM-HLD-005",
            "POL-SYN-AUTO-001",
            "2026-04-10",
            "mechanical_failure",
            "Panne moteur boite de vitesses sans collision.",
            2900.0,
        ),
        (
            "CLM-HLD-006",
            "POL-SYN-AUTO-004",
            "2026-07-22",
            "collision",
            "Choc lateral sur police responsabilite civile seule.",
            1700.0,
        ),
        (
            "CLM-HLD-007",
            "POL-SYN-AUTO-002",
            "2026-09-11",
            "mechanical_failure",
            "Casse turbo moteur sans choc externe.",
            3400.0,
        ),
    ]
    for cid, pid, inc_d, inc_t, desc, amt in excluded_specs:
        pdf_path = workspace / f"{cid}_estimate.pdf"
        create_pdf_estimate(
            pdf_path, f"DEV-{cid}", "Modele HLD", "moteur / carrosserie", amt, inc_d
        )
        expected_cites = ["C-02"] if inc_t == "mechanical_failure" else ["C-01"]
        cases.append(
            BenchmarkCase(
                claim=ClaimInput(
                    claim_id=cid,
                    policy_id=pid,
                    incident=IncidentInput(date=inc_d, type=inc_t, description=desc),
                    estimated_amount_eur=amt,
                    attachments=[AttachmentSpec(type="pdf", path=pdf_path.name)],
                ),
                base_dir=workspace,
                expected_coverage_decision="not_covered",
                expected_route="automatic",
                expected_fraud_positive=False,
                expected_required_citations=expected_cites,
                expected_eligible_amount_eur=0.0,
                expected_incident_date=inc_d,
                expected_estimate_amount_eur=amt,
            )
        )

    # 8-9: Incomplete evidence -> human_review (C-03)
    cases.append(
        BenchmarkCase(
            claim=ClaimInput(
                claim_id="CLM-HLD-008",
                policy_id="POL-SYN-AUTO-001",
                incident=IncidentInput(
                    date="2026-06-15",
                    type="collision",
                    description="Choc lateral gauche, devis en cours d'etablissement.",
                ),
                estimated_amount_eur=2100.0,
                attachments=[AttachmentSpec(type="image", path=left_dmg.name)],
            ),
            base_dir=workspace,
            expected_coverage_decision="undetermined",
            expected_route="human_review",
            expected_fraud_positive=False,
            expected_required_citations=["C-03"],
            expected_incident_date="2026-06-15",
        )
    )
    pdf_009 = workspace / "CLM-HLD-009_estimate.pdf"
    create_pdf_estimate(
        pdf_009, "DEV-HLD-009", "Modele HLD", "pare-chocs avant", 1600.0, "2026-06-21"
    )
    cases.append(
        BenchmarkCase(
            claim=ClaimInput(
                claim_id="CLM-HLD-009",
                policy_id="POL-SYN-AUTO-002",
                incident=IncidentInput(
                    date="2026-06-20",
                    type="collision",
                    description="Choc avant sans photo fournie.",
                ),
                estimated_amount_eur=1600.0,
                attachments=[AttachmentSpec(type="pdf", path=pdf_009.name)],
            ),
            base_dir=workspace,
            expected_coverage_decision="undetermined",
            expected_route="human_review",
            expected_fraud_positive=False,
            expected_required_citations=["C-03"],
            expected_incident_date="2026-06-20",
            expected_estimate_amount_eur=1600.0,
        )
    )

    # 10-11: Fraud-review cases (material contradictions)
    pdf_010 = workspace / "CLM-HLD-010_estimate.pdf"
    create_pdf_estimate(
        pdf_010, "DEV-HLD-010", "Modele HLD", "portiere avant gauche", 1900.0, "2026-08-01"
    )
    cases.append(
        BenchmarkCase(
            claim=ClaimInput(
                claim_id="CLM-HLD-010",
                policy_id="POL-SYN-AUTO-003",
                incident=IncidentInput(
                    date="2026-08-12",
                    type="collision",
                    description="Major overnight collision on left door.",
                ),
                estimated_amount_eur=8900.0,
                attachments=[
                    AttachmentSpec(type="image", path=left_dmg.name),
                    AttachmentSpec(type="pdf", path=pdf_010.name),
                ],
            ),
            base_dir=workspace,
            expected_coverage_decision="undetermined",
            expected_route="fraud_review",
            expected_fraud_positive=True,
            expected_required_citations=["C-01", "C-04"],
            expected_incident_date="2026-08-12",
            expected_estimate_amount_eur=1900.0,
        )
    )

    pdf_011 = workspace / "CLM-HLD-011_estimate.pdf"
    create_pdf_estimate(
        pdf_011, "DEV-HLD-011", "Modele HLD", "portiere avant gauche", 1200.0, "2026-09-01"
    )
    cases.append(
        BenchmarkCase(
            claim=ClaimInput(
                claim_id="CLM-HLD-011",
                policy_id="POL-SYN-AUTO-001",
                incident=IncidentInput(
                    date="2026-09-05",
                    type="collision",
                    description="Choc avant pare-chocs important declare.",
                ),
                estimated_amount_eur=6200.0,
                attachments=[
                    AttachmentSpec(type="image", path=left_dmg.name),
                    AttachmentSpec(type="pdf", path=pdf_011.name),
                ],
            ),
            base_dir=workspace,
            expected_coverage_decision="undetermined",
            expected_route="fraud_review",
            expected_fraud_positive=True,
            expected_required_citations=["C-01", "C-04"],
            expected_incident_date="2026-09-05",
            expected_estimate_amount_eur=1200.0,
        )
    )

    # 12: Borderline legitimate claim (+30% estimate gap -> human_review, NOT fraud_review)
    pdf_012 = workspace / "CLM-HLD-012_estimate.pdf"
    create_pdf_estimate(
        pdf_012, "DEV-HLD-012", "Modele HLD", "pare-chocs avant", 1800.0, "2026-10-12"
    )
    cases.append(
        BenchmarkCase(
            claim=ClaimInput(
                claim_id="CLM-HLD-012",
                policy_id="POL-SYN-AUTO-002",
                incident=IncidentInput(
                    date="2026-10-11",
                    type="collision",
                    description=(
                        "Choc pare-chocs avant, estimation initiale approximative du client."
                    ),
                ),
                estimated_amount_eur=2350.0,
                attachments=[
                    AttachmentSpec(type="image", path=front_dmg.name),
                    AttachmentSpec(type="pdf", path=pdf_012.name),
                ],
            ),
            base_dir=workspace,
            expected_coverage_decision="undetermined",
            expected_route="human_review",
            expected_fraud_positive=False,
            expected_required_citations=["C-01", "C-05"],
            expected_incident_date="2026-10-11",
            expected_estimate_amount_eur=1800.0,
            notes=(
                "Cas limite legitime : ecart modere (+30%) -> revue humaine sans escalade fraude."
            ),
        )
    )

    # 13: Genuine corner-impact false-positive / conservative over-escalation example
    # Legitimate corner collision (front bumper + left fender): client writes front bumper,
    # garage estimate mentions left fender -> conservatively triggers human_review
    pdf_013 = workspace / "CLM-HLD-013_estimate.pdf"
    create_pdf_estimate(
        pdf_013, "DEV-HLD-013", "Modele HLD", "aile avant gauche", 2100.0, "2026-10-18"
    )
    cases.append(
        BenchmarkCase(
            claim=ClaimInput(
                claim_id="CLM-HLD-013",
                policy_id="POL-SYN-AUTO-001",
                incident=IncidentInput(
                    date="2026-10-17",
                    type="collision",
                    description="Choc d'angle avant sur le pare-chocs avant.",
                ),
                estimated_amount_eur=2100.0,
                attachments=[
                    AttachmentSpec(type="image", path=left_dmg.name),
                    AttachmentSpec(type="pdf", path=pdf_013.name),
                ],
            ),
            base_dir=workspace,
            expected_coverage_decision="covered",
            expected_route="automatic",
            expected_fraud_positive=False,
            expected_required_citations=["C-01", "C-05"],
            expected_eligible_amount_eur=1800.0,
            expected_incident_date="2026-10-17",
            expected_estimate_amount_eur=2100.0,
            notes=(
                "Cas limite d'angle avant-gauche : le systeme sur-escalade en revue humaine "
                "(faux positif conservateur de zone)."
            ),
        )
    )

    return cases


def build_perturbation_suite(workspace: Path) -> list[BenchmarkCase]:
    """Generate 10 adversarial/degraded cases testing graceful failure handling."""
    workspace.mkdir(parents=True, exist_ok=True)
    cases: list[BenchmarkCase] = []

    sharp_img = workspace / "sharp-left.png"
    blurry_img = workspace / "blurry-left.png"
    dark_img = workspace / "dark-left.png"
    corrupt_img = workspace / "corrupt.png"
    empty_pdf = workspace / "empty.pdf"
    spoof_pdf = workspace / "spoofed.pdf"
    corrupt_svg = workspace / "broken.svg"
    valid_pdf = workspace / "valid.pdf"

    create_raster_vehicle_photo(sharp_img, damaged=True)
    create_raster_vehicle_photo(blurry_img, damaged=True, blurry=True)
    create_raster_vehicle_photo(dark_img, damaged=True, dark=True)
    corrupt_img.write_bytes(b"INVALID_PNG_CONTENT_12345")
    spoof_pdf.write_text("Ceci est un faux PDF en texte brut.", encoding="utf-8")
    corrupt_svg.write_text("<svg><unclosed>", encoding="utf-8")
    create_pdf_estimate(
        valid_pdf, "DEV-P-01", "VC-01", "portiere avant gauche", 1850.0, "2026-11-18"
    )

    # Empty single-page PDF with zero text
    pdf_blank = FPDF()
    pdf_blank.add_page()
    pdf_blank.output(str(empty_pdf))

    pert_specs = [
        (
            "CLM-PERT-01",
            "auto",
            "2026-11-17",
            "collision",
            "Missing attachment",
            [
                AttachmentSpec(type="image", path=sharp_img.name),
                AttachmentSpec(type="pdf", path="does-not-exist.pdf"),
            ],
            "human_review",
        ),
        (
            "CLM-PERT-02",
            "auto",
            "2026-11-17",
            "collision",
            "Corrupted PNG",
            [
                AttachmentSpec(type="image", path=corrupt_img.name),
                AttachmentSpec(type="pdf", path=valid_pdf.name),
            ],
            "human_review",
        ),
        (
            "CLM-PERT-03",
            "auto",
            "2026-11-17",
            "collision",
            "Blurry image",
            [
                AttachmentSpec(type="image", path=blurry_img.name),
                AttachmentSpec(type="pdf", path=valid_pdf.name),
            ],
            "human_review",
        ),
        (
            "CLM-PERT-04",
            "auto",
            "2026-11-17",
            "collision",
            "Dark underexposed image",
            [
                AttachmentSpec(type="image", path=dark_img.name),
                AttachmentSpec(type="pdf", path=valid_pdf.name),
            ],
            "human_review",
        ),
        (
            "CLM-PERT-05",
            "auto",
            "2026-11-17",
            "collision",
            "Empty scanned PDF",
            [
                AttachmentSpec(type="image", path=sharp_img.name),
                AttachmentSpec(type="pdf", path=empty_pdf.name),
            ],
            "human_review",
        ),
        (
            "CLM-PERT-06",
            "auto",
            "2026-11-17",
            "collision",
            "Magic byte spoofed PDF",
            [
                AttachmentSpec(type="image", path=sharp_img.name),
                AttachmentSpec(type="pdf", path=spoof_pdf.name),
            ],
            "human_review",
        ),
        (
            "CLM-PERT-07",
            "auto",
            "2026-11-17",
            "collision",
            "Path traversal attack",
            [AttachmentSpec(type="pdf", path="../../.env")],
            "human_review",
        ),
        (
            "CLM-PERT-08",
            "home",
            "2026-11-17",
            "collision",
            "Out of domain claim",
            [AttachmentSpec(type="pdf", path=valid_pdf.name)],
            "human_review",
        ),
        (
            "CLM-PERT-09",
            "auto",
            "2026-11-17",
            "collision",
            "Corrupted SVG file",
            [
                AttachmentSpec(type="image", path=corrupt_svg.name),
                AttachmentSpec(type="pdf", path=valid_pdf.name),
            ],
            "human_review",
        ),
        (
            "CLM-PERT-10",
            "auto",
            "2026-11-28",
            "collision",
            "Backdated estimate perturbation",
            [
                AttachmentSpec(type="image", path=sharp_img.name),
                AttachmentSpec(type="pdf", path=valid_pdf.name),
            ],
            "fraud_review",
        ),
    ]

    for cid, domain, inc_d, inc_t, desc, atts, exp_route in pert_specs:
        cases.append(
            BenchmarkCase(
                claim=ClaimInput(
                    claim_id=cid,
                    domain=domain,
                    policy_id="POL-SYN-AUTO-001",
                    incident=IncidentInput(date=inc_d, type=inc_t, description=desc),
                    estimated_amount_eur=8500.0 if cid == "CLM-PERT-10" else 1850.0,
                    attachments=atts,
                ),
                base_dir=workspace,
                expected_coverage_decision="undetermined",
                expected_route=exp_route,
                expected_fraud_positive=(exp_route == "fraud_review"),
                expected_required_citations=[],
                category="perturbation",
                notes=desc,
            )
        )
    return cases
