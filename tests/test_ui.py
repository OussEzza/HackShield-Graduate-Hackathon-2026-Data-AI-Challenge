"""Automated Streamlit UI verification using Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path

from pytest import MonkeyPatch
from streamlit.testing.v1 import AppTest

from vericlaim.config import Settings


def test_streamlit_app_renders_form_and_official_cases_without_exception(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))

    settings = Settings()
    app_path = settings.repo_root / "src" / "vericlaim" / "ui" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=45)
    at.run()
    assert not at.exception

    # Default mode is "Nouveau sinistre" -> switch to "Police personnalisee" reveals custom inputs
    policy_select = next(sb for sb in at.selectbox if sb.label == "Contrat d'assurance")
    policy_select.set_value("Police personnalisee").run()
    assert not at.exception
    assert any(ti.label == "Code police" for ti in at.text_input)

    # Submit form with custom policy
    assert len(at.button) >= 1
    at.button[0].click().run()
    assert not at.exception
    assert len(at.metric) >= 4

    # Switch navigation radio to "Dossiers synthetiques"
    at.sidebar.radio[0].set_value("Dossiers synthetiques").run()
    assert not at.exception
    assert len(at.metric) >= 4

    # Switch to CLM-SYN-003 (fraud_review -> triggers Human Review workflow panel)
    at.sidebar.selectbox[1].set_value("CLM-SYN-003").run()
    assert not at.exception

    # Switch to CLM-SYN-002 (human_review)
    at.sidebar.selectbox[1].set_value("CLM-SYN-002").run()
    assert not at.exception

    # Switch to "Simulations de robustesse" and confirm Human Review notes refresh across scenarios
    at.sidebar.radio[0].set_value("Simulations de robustesse").run()
    assert not at.exception
    notes_scenario_1 = next(
        ta.value for ta in at.text_area if ta.label == "Motif de verification & preuves controlees"
    )
    at.sidebar.selectbox[1].set_value(
        "Antidater le devis (-10 jours) & gonfler montant (9800 EUR)"
    ).run()
    assert not at.exception
    notes_scenario_2 = next(
        ta.value for ta in at.text_area if ta.label == "Motif de verification & preuves controlees"
    )
    assert notes_scenario_1 != notes_scenario_2
