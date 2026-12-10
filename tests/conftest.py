"""Pytest configuration ensuring deterministic, offline-safe defaults."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_local_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent a developer's local .env API keys from triggering live network calls in tests."""
    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("LLM_API_KEY", "")
