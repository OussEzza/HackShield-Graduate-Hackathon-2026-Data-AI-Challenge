"""Reproducible evaluation runner, metrics computation, and report artifact generator."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib import patches

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vericlaim.config import Settings
from vericlaim.decision.citation_validator import validate_decision_citations
from vericlaim.evaluation.benchmark_cases import (
    BenchmarkCase,
    build_holdout_suite,
    build_perturbation_suite,
)
from vericlaim.ingestion import load_expected_results, load_synthetic_claims
from vericlaim.pipeline import VeriClaimOrchestrator
from vericlaim.providers import LocalDeterministicLLMProvider, LocalOpenCVVisionProvider
from vericlaim.schemas import ClaimProcessingReport


def _evaluate_cases(
    orchestrator: VeriClaimOrchestrator,
    cases: list[BenchmarkCase],
    timing_repeats: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    stage_totals: dict[str, list[float]] = {}

    tp = fp = tn = fn = 0
    decision_correct = 0
    route_correct = 0
    human_review_count = 0
    valid_citations_count = 0
    evidence_support_count = 0
    invalid_output_count = 0
    extraction_checks = 0
    extraction_exact = 0

    for case in cases:
        allowed_roots = (case.base_dir, orchestrator.settings.data_dir)
        report: ClaimProcessingReport | None = None
        for rep in range(timing_repeats):
            t0 = time.perf_counter()
            report = orchestrator.process_claim(
                case.claim, base_dir=case.base_dir, allowed_roots=allowed_roots
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000)
            if rep == 0:
                for sm in report.telemetry.stage_metrics:
                    stage_totals.setdefault(sm.stage, []).append(sm.duration_ms)

        assert report is not None
        dec = report.decision
        cit_check = validate_decision_citations(
            dec,
            report.evidence_store,
            orchestrator.policy_analyzer.valid_clause_ids,
        )
        if cit_check.is_valid:
            valid_citations_count += 1
        if report.telemetry.evidence_store_valid and cit_check.is_valid:
            evidence_support_count += 1
        if not report.telemetry.evidence_store_valid or not cit_check.is_valid:
            invalid_output_count += 1

        if dec.coverage_decision == case.expected_coverage_decision:
            decision_correct += 1
        if dec.route == case.expected_route:
            route_correct += 1
        if dec.needs_human_review:
            human_review_count += 1

        pred_fraud = dec.route == "fraud_review" or dec.fraud_risk == "high"
        if case.expected_fraud_positive and pred_fraud:
            tp += 1
        elif not case.expected_fraud_positive and pred_fraud:
            fp += 1
        elif not case.expected_fraud_positive and not pred_fraud:
            tn += 1
        else:
            fn += 1

        # Extraction field accuracy where ground truth exists
        if case.expected_incident_date:
            extraction_checks += 1
            ev_d = report.evidence_store.get_evidence("ev-form-incident-date")
            if ev_d and ev_d.attributes.get("incident_date") == case.expected_incident_date:
                extraction_exact += 1
        if case.expected_estimate_amount_eur is not None:
            extraction_checks += 1
            ev_a = report.evidence_store.get_evidence("ev-pdf-estimate-amount")
            if ev_a and ev_a.attributes.get("amount_eur") == case.expected_estimate_amount_eur:
                extraction_exact += 1

        required_cites_ok = all(cid in dec.citations for cid in case.expected_required_citations)
        records.append(
            {
                "claim_id": case.claim.claim_id,
                "expected_coverage_decision": case.expected_coverage_decision,
                "actual_coverage_decision": dec.coverage_decision,
                "actual_decision": dec.decision,
                "expected_route": case.expected_route,
                "actual_route": dec.route,
                "fraud_score": dec.fraud_score,
                "fraud_risk": dec.fraud_risk,
                "expected_fraud_positive": case.expected_fraud_positive,
                "eligible_amount_eur": dec.eligible_amount_eur,
                "citations": dec.citations,
                "required_citations_ok": required_cites_ok,
                "citations_valid": cit_check.is_valid,
                "error_states": dec.error_states,
                "duration_ms": report.telemetry.total_duration_ms,
                "notes": case.notes,
            }
        )

    n = len(cases)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    summary = {
        "total_cases": n,
        "decision_accuracy": round(decision_correct / n, 4) if n else 0.0,
        "routing_accuracy": round(route_correct / n, 4) if n else 0.0,
        "human_review_rate": round(human_review_count / n, 4) if n else 0.0,
        "citation_validity_rate": round(valid_citations_count / n, 4) if n else 0.0,
        "evidence_support_rate": round(evidence_support_count / n, 4) if n else 0.0,
        "invalid_output_rate": round(invalid_output_count / n, 4) if n else 0.0,
        "extraction_exact_match_rate": (
            round(extraction_exact / extraction_checks, 4) if extraction_checks else None
        ),
        "fraud_metrics": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        },
        "latency_ms": {
            "observations": len(latencies_ms),
            "mean": round(float(np.mean(latencies_ms)), 3),
            "p50": round(float(np.percentile(latencies_ms, 50)), 3),
            "p95": round(float(np.percentile(latencies_ms, 95)), 3),
        },
        "stage_mean_ms": {
            stage: round(float(np.mean(vals)), 3) for stage, vals in stage_totals.items()
        },
        "estimated_cost_per_claim_usd": 0.0,
    }
    return records, summary


def _generate_figures(
    figures_dir: Path,
    holdout_records: list[dict[str, Any]],
    holdout_summary: dict[str, Any],
    vehide_metrics: dict[str, Any] | None = None,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Architecture flow diagram
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=180)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.5)
    ax.axis("off")
    boxes = [
        (
            0.4,
            3.8,
            2.2,
            1.0,
            "1. Entree & Securite\n(JSON, SVG/PNG, PDF/TXT)\nMagic bytes + Path guard",
            "#1E3A5F",
        ),
        (
            3.1,
            3.8,
            2.2,
            1.0,
            "2. Extraction Multimodale\nForm | Vision CV | PDF\nEvidenceStoreBuilder",
            "#2B6CB0",
        ),
        (5.8, 3.8, 2.3, 1.0, "3. EvidenceStore\nJSON Schema 2020-12\nIDs uniques ev-*", "#0F766E"),
        (
            8.5,
            3.8,
            2.1,
            1.0,
            "4. Analyse Contrat\nTF-IDF + Regles C-01..05\nCoherence & Fraude",
            "#4A5568",
        ),
        (
            3.4,
            1.5,
            2.8,
            1.1,
            "5. Arbitre Aveugle\nZero acces pieces brutes\nValidateur citations ev-*/C-*",
            "#7C2D12",
        ),
        (
            7.1,
            1.5,
            3.1,
            1.1,
            "6. Sortie Tracable\ncovered | not_covered | human_review\nLettre + Telemetrie",
            "#135432",
        ),
    ]
    for x, y, w, h, label, color in boxes:
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08",
            facecolor=color,
            edgecolor="#0F172A",
            linewidth=1.2,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            color="white",
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
        )
    arrows = [
        ((2.6, 4.3), (3.1, 4.3)),
        ((5.3, 4.3), (5.8, 4.3)),
        ((8.1, 4.3), (8.5, 4.3)),
        ((7.0, 3.8), (5.3, 2.6)),
        ((9.5, 3.8), (5.6, 2.6)),
        ((6.2, 2.05), (7.1, 2.05)),
    ]
    for start, end in arrows:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={"arrowstyle": "->", "lw": 1.8, "color": "#1E293B"},
        )
    ax.text(
        5.5,
        5.2,
        "Architecture VeriClaim (Squad ONEX) — Frontiere stricte EvidenceStore / Arbitre aveugle",
        ha="center",
        fontsize=11,
        fontweight="bold",
        color="#0F172A",
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "architecture_diagram.png", dpi=180)
    plt.close(fig)

    # 2. Confusion matrix for Fraud Detection on Holdout Set
    fm = holdout_summary["fraud_metrics"]
    matrix = np.array([[fm["tn"], fm["fp"]], [fm["fn"], fm["tp"]]])
    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=180)
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Non-Fraude (pred)", "Fraude-Review (pred)"])
    ax.set_yticks([0, 1], labels=["Non-Fraude (reel)", "Fraude-Review (reel)"])
    for i in range(2):
        for j in range(2):
            val = int(matrix[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
                color="white" if val > matrix.max() / 2 else "#0F172A",
            )
    n_holdout = len(holdout_records)
    ax.set_title(
        f"Matrice de confusion — Revue Fraude (Holdout n={n_holdout})",
        fontsize=10,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    # 3. Fraud score distribution by case
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=180)
    ids = [r["claim_id"].replace("CLM-", "") for r in holdout_records]
    scores = [r["fraud_score"] for r in holdout_records]
    colors = [
        "#C53030"
        if r["actual_route"] == "fraud_review"
        else ("#D97706" if r["actual_route"] == "human_review" else "#2B6CB0")
        for r in holdout_records
    ]
    ax.bar(ids, scores, color=colors)
    ax.axhline(0.30, color="#D97706", linestyle="--", linewidth=1.2, label="Seuil modere (0.30)")
    ax.axhline(0.60, color="#C53030", linestyle="--", linewidth=1.2, label="Seuil eleve (0.60)")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score de risque de fraude")
    ax.set_title(
        f"Distribution des scores de fraude — Jeu Holdout (n={n_holdout})",
        fontsize=10,
        fontweight="bold",
    )
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "fraud_scores_distribution.png", dpi=180)
    plt.close(fig)

    # 4. Stage latency breakdown
    stage_ms = holdout_summary["stage_mean_ms"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=180)
    stages = list(stage_ms.keys())
    vals = list(stage_ms.values())
    ax.barh(stages, vals, color="#1E3A5F")
    ax.set_xlabel("Latence moyenne (ms)")
    ax.set_title(
        "Latence moyenne par etape du pipeline (CPU local)", fontsize=10, fontweight="bold"
    )
    for idx, val in enumerate(vals):
        ax.text(val + 0.1, idx, f"{val:.2f} ms", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "latency_breakdown.png", dpi=180)
    plt.close(fig)

    # 5. VehiDE YOLOv8n per-class mAP@0.5 chart (when real training metrics exist)
    if vehide_metrics and vehide_metrics.get("per_class_validation"):
        per_cls = sorted(
            vehide_metrics["per_class_validation"],
            key=lambda c: c["mAP50"],
        )
        labels = [f"{c['label_fr']} ({c['class']})" for c in per_cls]
        map50_vals = [c["mAP50"] * 100 for c in per_cls]
        overall_map = vehide_metrics["overall_validation"]["mAP50"] * 100

        fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=180)
        bar_colors = ["#1E7E4A" if v >= overall_map else "#2B6CB0" for v in map50_vals]
        ax.barh(labels, map50_vals, color=bar_colors)
        ax.axvline(
            overall_map,
            color="#C53030",
            linestyle="--",
            linewidth=1.4,
            label=f"Moyenne globale mAP@0.5 = {overall_map:.1f}%",
        )
        ax.set_xlim(0, 88)
        ax.set_xlabel("mAP@0.5 (%) sur validation VehiDE (n=2 322 images, 6 030 instances)")
        ax.set_title(
            "Performance par classe — YOLOv8n entraine sur VehiDE (25 epoques, Tesla T4)",
            fontsize=10,
            fontweight="bold",
        )
        for idx, val in enumerate(map50_vals):
            ax.text(val + 1.0, idx, f"{val:.1f}%", va="center", fontsize=8.5)
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(figures_dir / "vehide_per_class_map.png", dpi=180)
        plt.close(fig)


def run_full_evaluation(settings: Settings | None = None) -> dict[str, Any]:
    """Execute starter dev, independent holdout, and perturbation suites and write results."""
    cfg = settings or Settings(llm_provider="local")
    # Keep cartoon OpenCV benchmarks deterministic even when real VehiDE weights exist
    orchestrator = VeriClaimOrchestrator(
        cfg,
        llm_provider=LocalDeterministicLLMProvider(),
        vision_provider=LocalOpenCVVisionProvider(),
    )
    cfg.results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Starter synthetic dataset (CLM-SYN-001..004)
    expected_map = load_expected_results(cfg.synthetic_dir / "expected-results.json")
    starter_cases: list[BenchmarkCase] = []
    starter_reports: dict[str, ClaimProcessingReport] = {}
    for claim, base_dir in load_synthetic_claims(cfg):
        exp = expected_map[claim.claim_id]
        starter_cases.append(
            BenchmarkCase(
                claim=claim,
                base_dir=base_dir,
                expected_coverage_decision=exp["coverage_decision"],
                expected_route=exp["route"],
                expected_fraud_positive=(exp["fraud_risk"] == "high"),
                expected_required_citations=list(exp["required_citations"]),
                expected_incident_date=claim.incident.date,
                expected_estimate_amount_eur=1850.0 if claim.claim_id == "CLM-SYN-001" else None,
                category="starter_synthetic",
            )
        )
        starter_reports[claim.claim_id] = orchestrator.process_claim(claim, base_dir=base_dir)

    starter_records, starter_summary = _evaluate_cases(
        orchestrator, starter_cases, timing_repeats=5
    )

    # Write results/example-decision.json (CLM-SYN-001) & results/synthetic-decisions.json
    syn_001 = starter_reports["CLM-SYN-001"].decision.model_dump(mode="json")
    (cfg.results_dir / "example-decision.json").write_text(
        json.dumps(syn_001, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (cfg.results_dir / "synthetic-decisions.json").write_text(
        json.dumps(
            [
                starter_reports[cid].decision.model_dump(mode="json")
                for cid in sorted(starter_reports)
            ],
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 2. Independent holdout & perturbation suites
    with tempfile.TemporaryDirectory(prefix="vc_eval_") as tmp_str:
        tmp_dir = Path(tmp_str)
        holdout_cases = build_holdout_suite(tmp_dir / "holdout")
        perturbation_cases = build_perturbation_suite(tmp_dir / "perturbations")

        holdout_records, holdout_summary = _evaluate_cases(
            orchestrator, holdout_cases, timing_repeats=5
        )
        pert_records, pert_summary = _evaluate_cases(
            orchestrator, perturbation_cases, timing_repeats=3
        )

    vehide_path = cfg.results_dir / "vehide-training-metrics.json"
    vehide_metrics = (
        json.loads(vehide_path.read_text(encoding="utf-8")) if vehide_path.exists() else None
    )

    _generate_figures(
        cfg.results_dir / "figures",
        holdout_records,
        holdout_summary,
        vehide_metrics=vehide_metrics,
    )

    full_summary: dict[str, Any] = {
        "starter_synthetic": {"summary": starter_summary, "cases": starter_records},
        "independent_holdout": {"summary": holdout_summary, "cases": holdout_records},
        "perturbation_suite": {"summary": pert_summary, "cases": pert_records},
        "vehide_vision_model": vehide_metrics
        or {
            "downloaded_locally": False,
            "reason": (
                "Jeu VehiDE (2.35 GB, Apache 2.0) non embarque dans GitHub ; "
                "adaptateur VIA JSON pret dans src/vericlaim/extractors/vehide_adapter.py "
                "pour entrainement GPU Colab."
            ),
        },
    }
    (cfg.results_dir / "evaluation-summary.json").write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    md_lines = [
        "# Evaluation Reproductible VeriClaim — Squad ONEX",
        "",
        "## 1. Jeu synthetique officiel (`data/synthetic-dataset/`, n=4)",
        "",
        f"- Exactitude des decisions : **{starter_summary['decision_accuracy'] * 100:.1f}%**",
        f"- Exactitude du routage : **{starter_summary['routing_accuracy'] * 100:.1f}%**",
        f"- Taux de revue humaine : **{starter_summary['human_review_rate'] * 100:.1f}%**",
        f"- Citations valides : **{starter_summary['citation_validity_rate'] * 100:.1f}%**",
        (
            f"- Latence moyenne / p95 : **{starter_summary['latency_ms']['mean']:.2f} ms** "
            f"/ **{starter_summary['latency_ms']['p95']:.2f} ms**"
        ),
        "",
        "| Dossier | Attendu | Obtenu | Route | Fraude | Montant | Citations requises OK |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in starter_records:
        md_lines.append(
            f"| `{r['claim_id']}` | `{r['expected_coverage_decision']}` / "
            f"`{r['expected_route']}` | `{r['actual_coverage_decision']}` | "
            f"`{r['actual_route']}` | {r['fraud_score']:.2f} (`{r['fraud_risk']}`) | "
            f"{r['eligible_amount_eur']} | "
            f"{'Oui' if r['required_citations_ok'] else 'Non'} |"
        )

    md_lines.extend(
        [
            "",
            (
                "## 2. Jeu Holdout synthetique independant "
                f"(PDF + PNG generes, n={holdout_summary['total_cases']})"
            ),
            "",
            f"- Exactitude des decisions : **{holdout_summary['decision_accuracy'] * 100:.1f}%**",
            f"- Exactitude du routage : **{holdout_summary['routing_accuracy'] * 100:.1f}%**",
            f"- Taux de revue humaine : **{holdout_summary['human_review_rate'] * 100:.1f}%**",
            f"- Fraude — Precision: **{holdout_summary['fraud_metrics']['precision']:.2f}**, "
            f"Rappel: **{holdout_summary['fraud_metrics']['recall']:.2f}**, "
            f"F1: **{holdout_summary['fraud_metrics']['f1']:.2f}**",
            (
                "- Extraction exact-match (date + montant devis) : "
                f"**{holdout_summary['extraction_exact_match_rate'] * 100:.1f}%**"
            ),
            (
                f"- Latence moyenne / p95 : **{holdout_summary['latency_ms']['mean']:.2f} ms** "
                f"/ **{holdout_summary['latency_ms']['p95']:.2f} ms**"
            ),
            "",
            "## 3. Suite de perturbations & robustesse (n=10)",
            "",
            f"- Routage prudent exact : **{pert_summary['routing_accuracy'] * 100:.1f}%**",
            f"- Taux de sortie invalide : **{pert_summary['invalid_output_rate'] * 100:.1f}%**",
            f"- Citations valides : **{pert_summary['citation_validity_rate'] * 100:.1f}%**",
        ]
    )
    if vehide_metrics:
        ov = vehide_metrics["overall_validation"]
        ds = vehide_metrics["dataset"]
        md_lines.extend(
            [
                "",
                "## 4. Detecteur visuel YOLOv8n entraine sur VehiDE (Colab T4 GPU -> ONNX CPU)",
                "",
                (
                    f"- Jeu : **{ds['train_images_used']}** images train, "
                    f"**{ds['val_images_used']}** images val (**{ds['val_instances']}** instances, "
                    f"**{ds['num_classes']}** classes)"
                ),
                (
                    f"- Validation globale : Precision **{ov['precision'] * 100:.1f}%**, "
                    f"Rappel **{ov['recall'] * 100:.1f}%**, "
                    f"mAP@0.5 **{ov['mAP50'] * 100:.1f}%**, "
                    f"mAP@0.5:0.95 **{ov['mAP50_95'] * 100:.1f}%**"
                ),
                (
                    f"- Latence d'inference : **{ov['gpu_inference_ms']} ms** (Tesla T4 GPU) | "
                    f"**{ov['cpu_onnx_mean_ms']} ms** (ONNX Runtime CPU local)"
                ),
            ]
        )
    (cfg.results_dir / "evaluation-report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return full_summary
