"""Phase 2 workflow graph: analysis -> plan -> draft -> persist -> approval -> execute -> audit.

    START -> classify -> extract -> normalize -> plan -> draft -> persist -> approval -> execute
                -> audit_log -> END          (other / scam / failures skip ahead to persist)

Approval integrity: the graph cannot approve anything. Humans record decisions in the DB through
the CLI/API (`agent.approvals.decide`), bound to the payload hash they saw, and then resume the
graph. The approval node only checks whether any action is still pending; the execute node runs
only actions whose stored approval matches their current payload (verified again in Executor).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from sqlalchemy.orm import Session, sessionmaker

from agent import approvals
from agent.config import Settings
from agent.executor import Executor
from agent.llm import LLMClient
from agent.nodes.classify import classify_node
from agent.nodes.draft import draft_node
from agent.nodes.extract import extract_node
from agent.nodes.normalize import normalize_node
from agent.nodes.plan import plan_node
from agent.schemas import Label, ReviewReason, ToolChoice
from agent.state import PipelineState
from db import tracker
from db.audit import audit
from db.models import ProcessedEmail


@dataclass
class Services:
    session_factory: sessionmaker[Session]
    executor: Executor
    llm: LLMClient
    settings: Settings


def _tools(state: PipelineState) -> list[ToolChoice]:
    plan = state.get("plan")
    return list(plan.tools) if plan else []


# --- routing ---------------------------------------------------------------------------------


def route_after_classify(state: PipelineState) -> Literal["extract", "persist"]:
    c = state.get("classification")
    if c is None or c.label is Label.OTHER:
        return "persist"
    if ReviewReason.SUSPECTED_SCAM in state.get("review_reasons", []):
        return "persist"
    return "extract"


def route_after_extract(state: PipelineState) -> Literal["normalize", "persist"]:
    return "persist" if state.get("extraction") is None else "normalize"


def route_after_plan(state: PipelineState) -> Literal["draft", "persist"]:
    return "draft" if ToolChoice.DRAFT_REPLY in _tools(state) else "persist"


# --- nodes -----------------------------------------------------------------------------------


def persist_node(state: PipelineState, svc: Services) -> dict:
    """Deterministic: write tracker updates and create proposals. No external calls."""
    email, settings = state["email"], svc.settings
    c, x, n = state.get("classification"), state.get("extraction"), state.get("normalized")
    tools = _tools(state)
    needs_review = bool(state.get("needs_review"))
    reasons: list[ReviewReason] = []
    action_ids: list[int] = []
    application_id = None

    with svc.session_factory() as s, s.begin():
        has_identity = bool(x and x.company and x.role)
        if c is not None and c.label is not Label.OTHER and x is not None and not has_identity:
            reasons.append(ReviewReason.MISSING_COMPANY_OR_ROLE)

        if ToolChoice.UPDATE_TRACKER in tools and has_identity and c is not None:
            deadline = n.deadline if n else None
            interview_at = n.interview_datetime if n else None
            if needs_review:  # a human confirms the status change first
                act = approvals.propose(
                    s, action_type="update_tracker", gmail_message_id=email.id,
                    dedup_key=f"update_tracker:{email.id}",
                    payload=approvals.UpdateTrackerPayload(
                        company=x.company, role=x.role, label=c.label.value,
                        deadline=deadline, interview_at=interview_at),
                    needs_review=True, review_note="Status change from an email flagged for review",
                )  # fmt: skip
                action_ids += [act.id] if act else []
            else:
                result = tracker.apply_update(
                    s, company=x.company, role=x.role, label=c.label, gmail_message_id=email.id,
                    actor="agent", deadline=deadline, interview_at=interview_at,
                )  # fmt: skip
                application_id = result.application_id
                if result.outcome == "blocked":
                    reasons.append(ReviewReason.TRACKER_TRANSITION_BLOCKED)
                if result.outcome == "reopened":
                    reasons.append(ReviewReason.TRACKER_REOPENED)
        elif has_identity:
            app = tracker.find_application(s, x.company, x.role)
            application_id = app.id if app else None

        draft = state.get("draft")
        if draft is not None:
            act = approvals.propose(
                s, action_type="send_email", gmail_message_id=email.id,
                dedup_key=f"send_email:{email.id}", application_id=application_id,
                payload=approvals.SendEmailPayload(to=email.sender, subject=draft.subject,
                                                   body=draft.body, in_reply_to=email.id),
                needs_review=needs_review,
            )  # fmt: skip
            action_ids += [act.id] if act else []

        if ToolChoice.PROPOSE_EVENT in tools and n is not None and has_identity:
            key_base = f"{tracker.normalize_key(x.company)}|{tracker.normalize_key(x.role)}"
            events = []
            if n.interview_datetime is not None:
                start = n.interview_datetime
                events.append(
                    (
                        "interview",
                        f"Interview: {x.company} - {x.role}",
                        start,
                        start + timedelta(minutes=settings.calendar.interview_minutes),
                    )
                )
            if n.deadline is not None:
                end = n.deadline
                what = "Offer response" if c.label is Label.OFFER else "Assessment"
                events.append(("deadline", f"{what} deadline: {x.company} - {x.role}",
                               end - timedelta(minutes=settings.calendar.deadline_reminder_minutes),
                               end))  # fmt: skip
            for kind, summary, start, end in events:
                act = approvals.propose(
                    s, action_type="create_event", gmail_message_id=email.id,
                    # Keyed on the event itself, so a forwarded copy of the same invite
                    # doesn't propose a second calendar event.
                    dedup_key=f"create_event:{key_base}|{kind}|{start.isoformat()}",
                    application_id=application_id,
                    payload=approvals.CreateEventPayload(
                        summary=summary, start=start, end=end,
                        link=n.interview_link if kind == "interview" else None),
                    needs_review=needs_review or n.timezone_ambiguous,
                    review_note="Timezone not stated in the email; check the time"
                    if n.timezone_ambiguous else None,
                )  # fmt: skip
                action_ids += [act.id] if act else []

        all_reasons = list(dict.fromkeys([*state.get("review_reasons", []), *reasons]))
        if (needs_review or reasons) and not action_ids:
            # Flagged but nothing to approve (e.g. a low-confidence "other", a suspected scam):
            # still put it in front of a human instead of letting it disappear silently.
            act = approvals.propose(
                s, action_type="review_email", gmail_message_id=email.id,
                dedup_key=f"review_email:{email.id}",
                payload=approvals.ReviewEmailPayload(
                    label=c.label.value if c else None,
                    confidence=round(c.confidence, 2) if c else None,
                    reasons=[r.value for r in all_reasons]),
                needs_review=True,
                review_note="The agent wasn't sure about this email. Check it in your inbox; "
                "approving records that you reviewed it.",
            )  # fmt: skip
            action_ids += [act.id] if act else []

        row = s.query(ProcessedEmail).filter_by(gmail_message_id=email.id).one()
        row.label = c.label.value if c else None
        row.confidence = c.confidence if c else None
        row.company = x.company if x else None
        row.role = x.role if x else None
        row.needs_review = needs_review or bool(reasons)
        row.review_reasons = [r.value for r in all_reasons]
        row.status = "awaiting_approval" if action_ids else "processed"

    return {
        "application_id": application_id,
        "action_ids": action_ids,
        "needs_review": bool(reasons),
        "review_reasons": reasons,
    }


def approval_node(state: PipelineState, svc: Services) -> dict:
    """Pause until no proposal for this email is pending. Never records decisions itself."""
    with svc.session_factory() as s:
        pending = approvals.pending_actions(s, state["email"].id)
        summary = [{"action_id": a.id, "type": a.type, "version": a.version,
                    "payload_hash": a.payload_hash} for a in pending]  # fmt: skip
    if summary:
        interrupt({"gmail_message_id": state["email"].id, "pending_actions": summary})
    return {}


def route_after_approval(state: PipelineState, svc: Services) -> Literal["approval", "execute"]:
    with svc.session_factory() as s:
        still_pending = approvals.pending_actions(s, state["email"].id)
    return "approval" if still_pending else "execute"


def execute_node(state: PipelineState, svc: Services) -> dict:
    results = []
    with svc.session_factory() as s:
        approved = [a.id for a in s.query(approvals.Action).filter(
            approvals.Action.id.in_(state.get("action_ids", [])),
            approvals.Action.status.in_(approvals.RETRYABLE_STATUSES),
        )]  # fmt: skip
    for action_id in approved:
        r = svc.executor.execute_action(action_id, actor="agent")
        results.append({"action_id": r.action_id, "status": r.status})
    return {"execution_results": results}


def audit_node(state: PipelineState, svc: Services) -> dict:
    email = state["email"]
    results = state.get("execution_results", [])
    cost = sum(u.cost_usd or 0.0 for u in state.get("llm_usage", []))
    with svc.session_factory() as s, s.begin():
        row = s.query(ProcessedEmail).filter_by(gmail_message_id=email.id).one()
        incomplete = any(r["status"] in ("failed", "unknown") for r in results)
        row.status = "needs_attention" if incomplete else "done"
        audit(s, "agent", "email_processed", gmail_message_id=email.id,
              label=row.label, needs_review=row.needs_review,
              actions=len(state.get("action_ids", [])),
              executed=sum(r["status"] == "executed" for r in results),
              llm_cost_usd=round(cost, 6))  # fmt: skip
    return {}


def build_workflow(svc: Services, checkpointer) -> CompiledStateGraph:
    llm, settings = svc.llm, svc.settings
    g = StateGraph(PipelineState)
    g.add_node("classify", lambda st: classify_node(st, llm, settings))
    g.add_node("extract", lambda st: extract_node(st, llm, settings))
    g.add_node("normalize", lambda st: normalize_node(st, settings))
    g.add_node("plan", lambda st: plan_node(st, llm, settings))
    g.add_node("draft", lambda st: draft_node(st, llm, settings))
    g.add_node("persist", lambda st: persist_node(st, svc))
    g.add_node("approval", lambda st: approval_node(st, svc))
    g.add_node("execute", lambda st: execute_node(st, svc))
    g.add_node("audit_log", lambda st: audit_node(st, svc))

    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", route_after_classify)
    g.add_conditional_edges("extract", route_after_extract)
    g.add_edge("normalize", "plan")
    g.add_conditional_edges("plan", route_after_plan)
    g.add_edge("draft", "persist")
    g.add_edge("persist", "approval")
    g.add_conditional_edges("approval", lambda st: route_after_approval(st, svc))
    g.add_edge("execute", "audit_log")
    g.add_edge("audit_log", END)
    return g.compile(checkpointer=checkpointer)
