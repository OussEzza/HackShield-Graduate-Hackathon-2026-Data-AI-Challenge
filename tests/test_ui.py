"""Automated Streamlit UI verification using Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path

from pytest import MonkeyPatch
from streamlit.testing.v1 import AppTest

from vericlaim.config import Settings


def test_streamlit_app_renders_official_cases_without_exception(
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
    assert len(at.metric) >= 4

    # Switch to CLM-SYN-003 (fraud_review)
    at.sidebar.selectbox[0].set_value("CLM-SYN-003").run()
    assert not at.exception

    # Switch to CLM-SYN-002 (human_review)
    at.sidebar.selectbox[0].set_value("CLM-SYN-002").run()
    assert not at.exception
