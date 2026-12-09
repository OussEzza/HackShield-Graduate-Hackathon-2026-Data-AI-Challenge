"""Draft settlement / review notification letter generator."""

from __future__ import annotations

from vericlaim.providers.base import LLMProvider
from vericlaim.schemas import DecisionResult, PolicyAnalysisResult


def generate_settlement_letter(
    decision: DecisionResult,
    policy_analysis: PolicyAnalysisResult,
    llm_provider: LLMProvider,
) -> str:
    """Generate a traceable French notification letter via the active LLM provider."""
    context = {
        "claim_id": decision.claim_id,
        "decision": decision.decision,
        "route": decision.route,
        "eligible_amount_eur": decision.eligible_amount_eur,
        "deductible_eur": policy_analysis.deductible_eur or 0.0,
        "citations": decision.citations,
        "explanation": decision.explanation,
    }
    return llm_provider.draft_letter(context)
