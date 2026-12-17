"""draft: LLM writes a reply proposal; code checks it never references anything new.

Phase 1 has no send path. The draft is only stored in state and shown in the CLI report.
"""

from __future__ import annotations

from agent.config import Settings
from agent.llm import LLMClient
from agent.mode import candidate_name
from agent.nodes._common import call_llm
from agent.nodes.normalize import format_datetime, unverified_references
from agent.prompt_loader import load_prompt, render_email
from agent.schemas import Draft, ReviewReason
from agent.state import PipelineState


def draft_node(state: PipelineState, llm: LLMClient, settings: Settings) -> dict:
    classification = state["classification"]
    assert classification is not None
    kind = settings.draft.kinds.get(classification.label)
    # No reply for labels without a draft kind (e.g. rejection), and never reply to a likely scam.
    if kind is None or ReviewReason.SUSPECTED_SCAM in state.get("review_reasons", []):
        return {"draft_kind": None, "draft": None}

    email = state["email"]
    extraction = state.get("extraction")
    normalized = state.get("normalized")
    ambiguous = bool(normalized and normalized.timezone_ambiguous)
    prompt = load_prompt("draft").render(
        email=render_email(email),
        candidate_name=candidate_name(settings.candidate.name),
        kind=kind.value,
        company=(extraction and extraction.company) or "unknown",
        role=(extraction and extraction.role) or "unknown",
        interview=format_datetime(normalized and normalized.interview_datetime, ambiguous),
        deadline=format_datetime(normalized and normalized.deadline, ambiguous),
    )
    result, update = call_llm(llm, "draft", Draft, prompt)
    if result is None:
        return update | {"draft_kind": kind, "draft": None}

    source = f"{email.sender}\n{email.to}\n{email.subject}\n{email.body}"
    unverified = unverified_references(f"{result.subject}\n{result.body}", source)
    if unverified:
        update |= {
            "needs_review": True,
            "review_reasons": [ReviewReason.DRAFT_UNVERIFIED_CONTENT],
            "errors": [f"draft: {len(unverified)} link(s)/address(es) not found in the email"],
        }
    return update | {"draft_kind": kind, "draft": result}
