"""classify: LLM labels the email; deterministic code decides whether a human must look."""

from __future__ import annotations

from agent.config import Settings
from agent.llm import LLMClient
from agent.nodes._common import call_llm
from agent.prompt_loader import load_prompt, render_email
from agent.schemas import Classification, Label, ReviewReason
from agent.state import PipelineState


def classify_node(state: PipelineState, llm: LLMClient, settings: Settings) -> dict:
    prompt = load_prompt("classify").render(email=render_email(state["email"]))
    result, update = call_llm(llm, "classify", Classification, prompt)
    if result is None:
        return update | {"classification": None}

    reasons: list[ReviewReason] = []
    if result.confidence < settings.classify.review_threshold:
        reasons.append(ReviewReason.LOW_CONFIDENCE)
    if result.suspected_scam:
        reasons.append(ReviewReason.SUSPECTED_SCAM)

    return update | {
        "classification": result,
        "skipped": result.label is Label.OTHER,
        "needs_review": bool(reasons),
        "review_reasons": reasons,
    }
