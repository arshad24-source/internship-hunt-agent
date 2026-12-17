"""The only code path that performs external side effects.

execute_action():
1. Locks the action and verifies its approval matches the exact current payload and version.
2. Refuses replays: an executed action is never run again.
3. Writes a persistent Execution row with an idempotency key *before* calling out.
4. If an earlier attempt's outcome is unknown, reconciles by looking the key up first.
5. Retries transient failures with backoff; never retries an uncertain outcome without reconciling.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from agent.approvals import ApprovalError, verify_for_execution
from agent.config import ExecutorConfig
from agent.schemas import Label
from db import tracker
from db.audit import audit
from db.models import Action, Execution
from mcp_server.backends import (
    CalendarBackend,
    GmailBackend,
    TransientToolError,
    UncertainOutcomeError,
)


@dataclass(frozen=True)
class ExecutionResult:
    action_id: int
    status: str  # executed | already_executed | failed | unknown
    external_id: str | None = None


class Executor:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        gmail: GmailBackend,
        calendar: CalendarBackend,
        config: ExecutorConfig,
        sleep=time.sleep,
    ) -> None:
        self._sf = session_factory
        self._gmail = gmail
        self._calendar = calendar
        self._cfg = config
        self._sleep = sleep

    # -- the external call for each action type --------------------------------------------

    def _lookup(self, action: Action, key: str) -> str | None:
        if action.type == "send_email":
            return self._gmail.find_sent(key)
        if action.type == "create_event":
            return self._calendar.find_event(key)
        return None  # tracker updates are local and transactional; nothing to reconcile

    def _perform(self, session: Session, action: Action, key: str) -> str:
        p = action.payload
        if action.type == "send_email":
            return self._gmail.send(to=p["to"], subject=p["subject"], body=p["body"],
                                    in_reply_to=p.get("in_reply_to"),
                                    thread_id=p.get("thread_id"), idempotency_key=key)  # fmt: skip
        if action.type == "create_event":
            return self._calendar.create_event(
                summary=p["summary"], start=datetime.fromisoformat(p["start"]),
                end=datetime.fromisoformat(p["end"]), description=p.get("description"),
                link=p.get("link"), idempotency_key=key,
            )  # fmt: skip
        if action.type == "review_email":
            return "reviewed"  # a recorded human check; nothing external happens

        if action.type == "update_tracker":

            def dt(v):
                return datetime.fromisoformat(v) if v else None

            result = tracker.apply_update(
                session, company=p["company"], role=p["role"], label=Label(p["label"]),
                gmail_message_id=action.gmail_message_id, actor="executor",
                deadline=dt(p.get("deadline")), interview_at=dt(p.get("interview_at")),
            )  # fmt: skip
            return f"application:{result.application_id}:{result.outcome}"
        raise ApprovalError(f"unknown action type {action.type!r}")

    # -- main entry ------------------------------------------------------------------------

    def execute_action(self, action_id: int, actor: str = "executor") -> ExecutionResult:
        for attempt in range(1, self._cfg.max_attempts + 1):
            try:
                return self._attempt(action_id, actor)
            except TransientToolError:
                if attempt == self._cfg.max_attempts:
                    return ExecutionResult(action_id, "failed")
                self._sleep(self._cfg.backoff_seconds * attempt)
        return ExecutionResult(action_id, "failed")  # pragma: no cover

    def _attempt(self, action_id: int, actor: str) -> ExecutionResult:
        # Phase A: verify and claim, in one transaction. Errors are raised only after commit so
        # the audit entry explaining a refusal is kept.
        refusal: ApprovalError | None = None
        early: ExecutionResult | None = None
        with self._sf() as s, s.begin():
            action = s.get(Action, action_id, with_for_update=True)
            if action is None:
                raise ApprovalError(f"action {action_id} not found")
            key = f"act-{action.id}-v{action.version}"
            if action.status == "executed":
                audit(s, actor, "replay_blocked", gmail_message_id=action.gmail_message_id,
                      action_id=action.id)  # fmt: skip
                ex = s.scalar(select(Execution).where(Execution.action_id == action.id,
                                                      Execution.status == "succeeded"))  # fmt: skip
                external = ex.external_id if ex else None
                early = ExecutionResult(action.id, "already_executed", external)
            else:
                try:
                    verify_for_execution(s, action)
                except ApprovalError as e:
                    refusal = e
                    audit(s, actor, "execution_refused", gmail_message_id=action.gmail_message_id,
                          action_id=action.id, reason=str(e))  # fmt: skip
            if early is None and refusal is None:
                ex = s.scalar(select(Execution).where(Execution.idempotency_key == key))
                found = None
                if ex is not None and ex.status in ("started", "unknown"):
                    found = self._lookup(action, key)
                if found is not None:  # the earlier attempt did go through
                    ex.status, ex.external_id = "succeeded", found
                    action.status = "executed"
                    audit(s, actor, "execution_reconciled",
                          gmail_message_id=action.gmail_message_id, action_id=action.id,
                          idempotency_key=key)  # fmt: skip
                    early = ExecutionResult(action.id, "executed", found)
                else:
                    if ex is None:
                        ex = Execution(
                            action_id=action.id, idempotency_key=key, status="started", attempts=0
                        )
                        s.add(ex)
                    ex.status, ex.attempts = "started", ex.attempts + 1
                    action.status = "executing"
        if refusal is not None:
            raise refusal
        if early is not None:
            return early

        # Phase B: the external call. The 'started' row above survives a crash, so a later run
        # reconciles instead of sending twice.
        transient: TransientToolError | None = None
        result: ExecutionResult
        with self._sf() as s, s.begin():
            action = s.get(Action, action_id, with_for_update=True)
            ex = s.scalar(select(Execution).where(Execution.idempotency_key == key))
            try:
                external_id = self._perform(s, action, key)
            except UncertainOutcomeError as e:
                ex.status, ex.error, action.status = "unknown", type(e).__name__, "unknown"
                audit(s, actor, "execution_uncertain", gmail_message_id=action.gmail_message_id,
                      action_id=action.id, idempotency_key=key)  # fmt: skip
                result = ExecutionResult(action.id, "unknown")
            except TransientToolError as e:
                transient = e
                ex.status, ex.error, action.status = "failed", type(e).__name__, "failed"
                audit(s, actor, "execution_failed", gmail_message_id=action.gmail_message_id,
                      action_id=action.id, error=type(e).__name__, retryable=True)  # fmt: skip
                result = ExecutionResult(action.id, "failed")
            else:
                ex.status, ex.external_id, ex.error = "succeeded", external_id, None
                action.status = "executed"
                audit(s, actor, "action_executed", gmail_message_id=action.gmail_message_id,
                      action_id=action.id, action_type=action.type, idempotency_key=key,
                      external_id=external_id)  # fmt: skip
                result = ExecutionResult(action.id, "executed", external_id)
        if transient is not None:
            raise transient
        return result

    def reconcile_unknown(self, actor: str = "executor") -> list[ExecutionResult]:
        """Resolve actions whose last attempt had an unknown outcome."""
        with self._sf() as s:
            ids = list(s.scalars(select(Action.id).where(Action.status == "unknown")))
        return [self.execute_action(i, actor) for i in ids]
