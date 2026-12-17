"""fetch_new_emails and resume: the entry points around the per-email workflow graph.

Each Gmail message gets its own graph thread (`email:<gmail id>`). A unique constraint on
processed_emails.gmail_message_id means a message is picked up at most once, even if two syncs
run at the same time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from sqlalchemy.exc import IntegrityError

from agent import approvals
from agent.state import initial_state
from agent.tracing import get_tracer
from agent.workflow import Services
from db.audit import audit
from db.models import ProcessedEmail
from mcp_server.backends import GmailBackend


def thread_config(gmail_message_id: str) -> dict:
    return {"configurable": {"thread_id": f"email:{gmail_message_id}"}}


@dataclass
class SyncReport:
    picked_up: list[str] = field(default_factory=list)
    skipped_duplicates: int = 0
    awaiting_approval: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


def _claim(svc: Services, gmail_message_id: str) -> bool:
    try:
        with svc.session_factory() as s, s.begin():
            s.add(ProcessedEmail(gmail_message_id=gmail_message_id,
                                 graph_thread_id=f"email:{gmail_message_id}"))  # fmt: skip
            audit(s, "agent", "email_claimed", gmail_message_id=gmail_message_id)
        return True
    except IntegrityError:
        return False


def sync_inbox(
    svc: Services, gmail: GmailBackend, graph: CompiledStateGraph, limit: int | None = None
) -> SyncReport:
    report = SyncReport()
    for message_id in gmail.list_message_ids():
        if limit is not None and len(report.picked_up) >= limit:
            break
        if not _claim(svc, message_id):
            report.skipped_duplicates += 1
            continue
        report.picked_up.append(message_id)
        try:
            email = gmail.get_message(message_id)
            with get_tracer().email(message_id):
                result = graph.invoke(initial_state(email), thread_config(message_id))
        except Exception as e:  # record and continue with the next email
            with svc.session_factory() as s, s.begin():
                row = s.query(ProcessedEmail).filter_by(gmail_message_id=message_id).one()
                row.status, row.error = "failed", type(e).__name__
                audit(s, "agent", "email_failed", gmail_message_id=message_id,
                      error=type(e).__name__)  # fmt: skip
            report.failed.append(message_id)
            continue
        if result.get("__interrupt__"):
            report.awaiting_approval.append(message_id)
    get_tracer().flush()
    return report


def resume(svc: Services, graph: CompiledStateGraph, gmail_message_id: str) -> dict:
    """Continue an email's graph after humans recorded decisions in the DB."""
    return graph.invoke(Command(resume={"decisions_recorded": True}),
                        thread_config(gmail_message_id))  # fmt: skip


def decide_and_resume(
    svc: Services,
    graph: CompiledStateGraph,
    action_id: int,
    *,
    decision: str,
    decided_by: str,
    expected_hash: str,
) -> dict | None:
    """Record one human decision; resume the email's graph once nothing is pending for it."""
    with svc.session_factory() as s, s.begin():
        approvals.decide(s, action_id, decision=decision, decided_by=decided_by,
                         expected_hash=expected_hash)  # fmt: skip
        gmail_id = s.get(approvals.Action, action_id).gmail_message_id
        still_pending = approvals.pending_actions(s, gmail_id)
    if still_pending:
        return None
    return resume(svc, graph, gmail_id)
