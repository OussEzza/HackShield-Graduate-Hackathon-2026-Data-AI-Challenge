"""Enterprise Streamlit adjuster interface for VeriClaim (Squad ONEX)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from vericlaim.config import ALLOWED_ALL_EXTENSIONS, Settings
from vericlaim.ingestion import (
    list_available_case_ids,
    load_claim_by_id,
    load_expected_results,
)
from vericlaim.pipeline import VeriClaimOrchestrator
from vericlaim.schemas import AttachmentSpec, ClaimInput, ClaimProcessingReport

st.set_page_config(
    page_title="VeriClaim — Arbitrage Sinistres Auto | ONEX",
    page_icon="🛡️",
    layout="wide",
)

_ENTERPRISE_CSS = """
<style>
  .stApp {
      background-color: #F6F8FB;
      color: #1A2433;
  }
  .vc-header {
      background: #0F2A4A;
      color: #FFFFFF;
      padding: 1.1rem 1.4rem;
      border-radius: 6px;
      margin-bottom: 1rem;
      border-left: 6px solid #2B6CB0;
  }
  .vc-header h1 {
      margin: 0;
      font-size: 1.45rem;
      font-weight: 700;
      letter-spacing: -0.01em;
  }
  .vc-header p {
      margin: 0.25rem 0 0 0;
      font-size: 0.9rem;
      color: #D6E2F0;
  }
  .vc-banner {
      padding: 0.9rem 1.2rem;
      border-radius: 6px;
      margin-bottom: 1rem;
      font-weight: 600;
      border-left: 6px solid;
  }
  .vc-covered {
      background: #E8F5EE;
      color: #135432;
      border-color: #1E7E4A;
  }
  .vc-not-covered {
      background: #F4F5F7;
      color: #2D3748;
      border-color: #4A5568;
  }
  .vc-human {
      background: #FFF7E6;
      color: #7C4A03;
      border-color: #D97706;
  }
  .vc-fraud {
      background: #FDECEC;
      color: #7F1D1D;
      border-color: #C53030;
  }
  .vc-disclaimer {
      background: #EDF2F7;
      border-left: 4px solid #4A5568;
      padding: 0.65rem 0.9rem;
      font-size: 0.85rem;
      color: #2D3748;
      border-radius: 4px;
      margin-top: 0.5rem;
  }
</style>
"""


def _render_decision_banner(report: ClaimProcessingReport) -> None:
    dec = report.decision
    if dec.route == "fraud_review":
        css_cls = "vc-fraud"
        title = "REVUE FRAUDE REQUISE — ESCALADE GESTIONNAIRE"
    elif dec.needs_human_review or dec.decision == "human_review":
        css_cls = "vc-human"
        title = "REVUE HUMAINE OBLIGATOIRE — DOSSIER SUSPENDU"
    elif dec.decision == "covered":
        css_cls = "vc-covered"
        title = "COUVERT — DECISION AUTOMATIQUE VALIDEE"
    else:
        css_cls = "vc-not-covered"
        title = "NON COUVERT — EXCLUSION CONTRACTUELLE"

    st.markdown(
        f"""
        <div class="vc-banner {css_cls}">
            <div style="font-size:1.05rem;">{title}</div>
            <div style="font-weight:400; font-size:0.9rem; margin-top:0.25rem;">
                {dec.explanation}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _apply_perturbation(
    claim: ClaimInput,
    base_dir: Path,
    perturbation: str,
    tmp_dir: Path,
) -> tuple[ClaimInput, Path]:
    """Create a controlled perturbed copy of a claim for live jury demonstrations."""
    if perturbation == "Supprimer le devis (piece manquante C-03)":
        filtered = [
            att for att in claim.normalized_attachments() if att.type not in {"pdf", "text"}
        ]
        updated = claim.model_copy(
            update={"attachments": [AttachmentSpec(type=a.type, path=a.path) for a in filtered]}
        )
        return updated, base_dir

    if perturbation == "Antidater le devis (-10 jours) & gonfler montant (9800 EUR)":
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
        new_atts = []
        for att in claim.normalized_attachments():
            if att.type in {"pdf", "text"}:
                new_atts.append(AttachmentSpec(type="text", path=est_file.name))
            else:
                src = (base_dir / att.path).resolve()
                dst = tmp_dir / src.name
                dst.write_bytes(src.read_bytes())
                new_atts.append(AttachmentSpec(type=att.type, path=dst.name))

        updated = claim.model_copy(
            update={
                "estimated_amount_eur": 9800.0,
                "attachments": new_atts,
            }
        )
        return updated, tmp_dir

    if perturbation == "Image corrompue (octets aleatoires .png)":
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

    return claim, base_dir


def _render_report(
    report: ClaimProcessingReport,
    claim: ClaimInput,
    base_dir: Path,
    expected_entry: dict[str, object] | None,
) -> None:
    _render_decision_banner(report)
    dec = report.decision

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Decision", dec.decision)
    c2.metric("Routage", dec.route)
    c3.metric(
        "Montant eligible",
        f"{dec.eligible_amount_eur:.0f} EUR"
        if dec.eligible_amount_eur is not None
        else "En attente",
    )
    c4.metric(
        "Risque fraude",
        f"{dec.fraud_score:.2f} ({dec.fraud_risk})",
    )
    c5.metric(
        "Latence / Cout",
        f"{report.telemetry.total_duration_ms:.1f} ms | ${report.telemetry.estimated_cost_usd:.4f}",
    )

    if expected_entry:
        st.caption(
            f"Reference attendue (`expected-results.json`) — "
            f"coverage_decision=`{expected_entry.get('coverage_decision')}`, "
            f"route=`{expected_entry.get('route')}`, "
            f"fraud_risk=`{expected_entry.get('fraud_risk')}`, "
            f"required_citations=`{expected_entry.get('required_citations')}`"
        )

    tabs = st.tabs(
        [
            "1. Synthese & Citations",
            "2. EvidenceStore & Pieces",
            "3. Contrat & Clauses",
            "4. Analyse Fraude & Coherence",
            "5. Lettre & Telemetrie",
        ]
    )

    with tabs[0]:
        col_a, col_b = st.columns([1.2, 1])
        with col_a:
            st.subheader("Dossier entrant")
            st.json(claim.model_dump(mode="json"))
        with col_b:
            st.subheader("Decision structuree (JSON)")
            st.json(dec.model_dump(mode="json"))
            st.write("**Citations verifiees :**", ", ".join(f"`{c}`" for c in dec.citations))
            if dec.error_states:
                st.warning(f"Etats d'erreur / vigilance : {', '.join(dec.error_states)}")

    with tabs[1]:
        st.subheader("Preuves extraites (EvidenceStore)")
        ev_rows = [
            {
                "evidence_id": ev.evidence_id,
                "source_type": ev.source_type,
                "source_ref": ev.source_ref,
                "confidence": ev.confidence,
                "claim": ev.claim,
            }
            for ev in report.evidence_store.evidences
        ]
        st.dataframe(pd.DataFrame(ev_rows), use_container_width=True, hide_index=True)

        st.subheader("Validation des pieces jointes")
        att_rows = [att.model_dump() for att in report.validated_attachments]
        st.dataframe(pd.DataFrame(att_rows), use_container_width=True, hide_index=True)

        with st.expander("Apercu des images du dossier et JSON contrat EvidenceStore"):
            for att in report.validated_attachments:
                if (
                    att.is_valid
                    and att.resolved_path
                    and att.modality in {"image_svg", "image_raster"}
                ):
                    img_path = Path(att.resolved_path)
                    if img_path.exists():
                        if att.modality == "image_svg":
                            st.caption(img_path.name)
                            st.image(img_path.read_text(encoding="utf-8"), width=420)
                        else:
                            st.image(str(img_path), caption=img_path.name, width=420)
            st.json(report.evidence_store.to_contract_dict())

    with tabs[2]:
        pa = report.policy_analysis
        st.subheader("Analyse contractuelle")
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Police", pa.policy_id or "Introuvable")
        p2.metric(
            "Couverture",
            "Oui" if pa.is_covered else ("Exclue" if pa.is_excluded else "Indeterminee"),
        )
        p3.metric(
            "Franchise", f"{pa.deductible_eur:.0f} EUR" if pa.deductible_eur is not None else "N/A"
        )
        p4.metric(
            "Devis retenu",
            f"{pa.repair_estimate_eur:.0f} EUR"
            if pa.repair_estimate_eur is not None
            else "Manquant",
        )
        st.write(pa.rationale)

        if pa.matched_clauses:
            clause_rows = [
                {
                    "clause_id": c.clause_id,
                    "titre": c.title,
                    "score_tfidf": c.relevance_score,
                    "texte": c.text,
                }
                for c in pa.matched_clauses
            ]
            st.dataframe(pd.DataFrame(clause_rows), use_container_width=True, hide_index=True)

    with tabs[3]:
        fa = report.fraud_assessment
        cr = report.consistency_report
        st.subheader("Signaux de risque de fraude")
        st.markdown(f'<div class="vc-disclaimer">{fa.disclaimer}</div>', unsafe_allow_html=True)

        if fa.signals:
            sig_df = pd.DataFrame(
                [
                    {
                        "signal_id": s.signal_id,
                        "severite": s.severity,
                        "poids": s.weight,
                        "contribution": s.contribution,
                        "preuves_citees": ", ".join(s.evidence_ids),
                        "description": s.description,
                    }
                    for s in fa.signals
                ]
            )
            st.dataframe(sig_df, use_container_width=True, hide_index=True)
            st.bar_chart(sig_df.set_index("signal_id")["contribution"])
        else:
            st.info(" ; ".join(fa.summary_signals))

        st.subheader(f"Audit de coherence : `{cr.status}`")
        if cr.issues:
            st.dataframe(
                pd.DataFrame([i.model_dump() for i in cr.issues]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.success("Aucune incoherence detectee entre les modalites.")

    with tabs[4]:
        st.subheader("Projet de courrier assure")
        st.text_area("Lettre generee", report.settlement_letter, height=230)

        st.subheader("Telemetrie d'execution par etape")
        tel_df = pd.DataFrame([m.model_dump() for m in report.telemetry.stage_metrics])
        st.dataframe(tel_df, use_container_width=True, hide_index=True)
        st.caption(
            f"Mode fournisseur : `{report.telemetry.provider_mode}` | "
            f"EvidenceStore valide : `{report.telemetry.evidence_store_valid}` | "
            f"Citations valides : `{report.telemetry.citations_valid}` | "
            f"Retries schema : `{report.telemetry.schema_retries}`"
        )


def main() -> None:
    st.markdown(_ENTERPRISE_CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="vc-header">
            <h1>VeriClaim — Poste de Triage & Arbitrage Automobile (Squad ONEX)</h1>
            <p>Architecture multimodale deterministe : EvidenceStore type et arbitre aveugle</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    settings = Settings()
    orchestrator = VeriClaimOrchestrator(settings)
    expected_map = load_expected_results(settings.synthetic_dir / "expected-results.json")

    with st.sidebar:
        st.header("Selection du dossier")
        mode = st.radio(
            "Source",
            [
                "Dossiers synthetiques officiels",
                "Simulation de perturbation",
                "Importer un dossier",
            ],
        )

    if mode == "Dossiers synthetiques officiels":
        cases = list_available_case_ids(settings)
        default_idx = cases.index("CLM-SYN-001") if "CLM-SYN-001" in cases else 0
        selected_id = st.sidebar.selectbox("Identifiant du sinistre", cases, index=default_idx)
        claim, base_dir = load_claim_by_id(selected_id, settings)
        report = orchestrator.process_claim(claim, base_dir=base_dir)
        _render_report(report, claim, base_dir, expected_map.get(selected_id))

    elif mode == "Simulation de perturbation":
        perturbation = st.sidebar.selectbox(
            "Scenario de perturbation sur CLM-SYN-001",
            [
                "Supprimer le devis (piece manquante C-03)",
                "Antidater le devis (-10 jours) & gonfler montant (9800 EUR)",
                "Image corrompue (octets aleatoires .png)",
            ],
        )
        base_claim, base_dir = load_claim_by_id("CLM-SYN-001", settings)
        with tempfile.TemporaryDirectory(prefix="vc_perturb_") as tmp_str:
            tmp_dir = Path(tmp_str)
            p_claim, p_dir = _apply_perturbation(base_claim, base_dir, perturbation, tmp_dir)
            report = orchestrator.process_claim(
                p_claim,
                base_dir=p_dir,
                allowed_roots=(p_dir, settings.data_dir),
            )
            st.info(f"Perturbation active : **{perturbation}**")
            _render_report(report, p_claim, p_dir, None)

    else:
        st.sidebar.caption("Deposez un formulaire claim.json et les pieces associees.")
        claim_file = st.sidebar.file_uploader("Formulaire JSON (claim.json)", type=["json"])
        attachments = st.sidebar.file_uploader(
            "Pieces jointes (images, PDF, TXT)",
            type=[ext.lstrip(".") for ext in sorted(ALLOWED_ALL_EXTENSIONS - {".json"})],
            accept_multiple_files=True,
        )
        if st.sidebar.button("Analyser le dossier", type="primary"):
            if claim_file is None:
                st.error("Veuillez fournir un fichier claim.json.")
                return
            try:
                claim_payload = json.loads(claim_file.getvalue().decode("utf-8"))
                claim = ClaimInput.model_validate(claim_payload)
            except Exception as exc:
                st.error(f"Erreur de lecture du formulaire JSON : {exc}")
                return

            with tempfile.TemporaryDirectory(prefix="vc_upload_") as tmp_str:
                tmp_dir = Path(tmp_str)
                for up in attachments or []:
                    safe_name = Path(up.name).name
                    (tmp_dir / safe_name).write_bytes(up.getvalue())
                report = orchestrator.process_claim(
                    claim,
                    base_dir=tmp_dir,
                    allowed_roots=(tmp_dir,),
                )
                _render_report(report, claim, tmp_dir, None)
        else:
            st.info("Chargez un dossier dans le panneau de gauche puis cliquez sur Analyser.")


if __name__ == "__main__":
    main()
