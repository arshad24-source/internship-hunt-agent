"""plan: the agent decides which tools fit this email; code enforces what's permitted.

The LLM's choice is filtered against `settings.plan.allowed_tools[label]`, so even a fully
successful prompt injection can't select a tool the label doesn't allow. And every tool here only
produces *proposals*; execution happens later, only after human approval.
"""

from __future__ import annotations

from agent.config import Settings
from agent.llm import LLMClient
from agent.nodes._common import call_llm
from agent.nodes.normalize import format_datetime
from agent.prompt_loader import load_prompt, render_email
from agent.schemas import Plan, ReviewReason, ToolChoice
from agent.state import PipelineState


def plan_node(state: PipelineState, llm: LLMClient, settings: Settings) -> dict:
    c = state["classification"]
    assert c is not None
    allowed = settings.plan.allowed_tools.get(c.label, [])
    x = state.get("extraction")
    n = state.get("normalized")
    ambiguous = bool(n and n.timezone_ambiguous)
    prompt = load_prompt("plan").render(
        email=render_email(state["email"]),
        label=c.label.value,
        allowed_tools=", ".join(t.value for t in allowed),
        company=(x and x.company) or "unknown",
        role=(x and x.role) or "unknown",
        interview=format_datetime(n and n.interview_datetime, ambiguous),
        deadline=format_datetime(n and n.deadline, ambiguous),
        sender=state["email"].sender,
    )
    result, update = call_llm(llm, "plan", Plan, prompt)
    if result is None:
        # Fall back to the safest useful plan: record status only if possible; a human reviews.
        safe = [ToolChoice.UPDATE_TRACKER] if ToolChoice.UPDATE_TRACKER in allowed else []
        return update | {"plan": Plan(tools=safe, reason="Plan step failed; fallback.")}

    chosen = list(dict.fromkeys(t for t in result.tools if t in allowed))  # filter + dedupe
    dropped = [t for t in result.tools if t not in allowed]
    reasons: list[ReviewReason] = []
    if ToolChoice.REQUEST_CLARIFICATION in chosen:
        reasons.append(ReviewReason.AGENT_REQUESTED_CLARIFICATION)
    plan = Plan(tools=chosen, reason=result.reason)
    errors = [f"plan: dropped disallowed tools {[t.value for t in dropped]}"] if dropped else []
    return update | {
        "plan": plan,
        "needs_review": bool(reasons),
        "review_reasons": reasons,
        "errors": errors,
    }
