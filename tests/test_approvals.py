"""Phase 2: approval integrity and the executor (no side effects without a matching approval)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select, update

from agent import approvals
from agent.executor import Executor
from db.audit import audit
from db.models import Action, AuditLog, Execution
from mcp_server.backends import (
    Faults,
    MockCalendar,
    MockGmail,
    TransientToolError,
)

SGT = timezone(timedelta(hours=8))
EMAIL = {"to": "mei@acme.example", "subject": "Re: Interview", "body": "Confirmed.\n\nSam Tan",
         "in_reply_to": "syn-0001"}  # fmt: skip


@pytest.fixture
def parts(session_factory, settings):
    gmail, cal = MockGmail(session_factory, Faults()), MockCalendar(session_factory, Faults())
    ex = Executor(session_factory, gmail, cal, settings.executor, sleep=lambda s: None)
    return session_factory, gmail, cal, ex


def propose_email(sf, key="send_email:syn-0001", payload=EMAIL) -> Action:
    with sf() as s, s.begin():
        return approvals.propose(s, action_type="send_email", payload=payload,
                                 gmail_message_id="syn-0001", dedup_key=key)  # fmt: skip


def approve(sf, action: Action, decision="approved") -> None:
    with sf() as s, s.begin():
        current = s.get(Action, action.id)
        approvals.decide(s, action.id, decision=decision, decided_by="arshad",
                         expected_hash=current.payload_hash)  # fmt: skip


def status_of(sf, action_id: int) -> str:
    with sf() as s:
        return s.get(Action, action_id).status


class TestNoSideEffectWithoutApproval:
    def test_pending_action_is_refused(self, parts) -> None:
        sf, gmail, _, ex = parts
        a = propose_email(sf)
        with pytest.raises(approvals.ApprovalError, match="pending"):
            ex.execute_action(a.id)
        assert gmail.sent_count() == 0

    def test_rejected_action_is_refused(self, parts) -> None:
        sf, gmail, _, ex = parts
        a = propose_email(sf)
        approve(sf, a, "rejected")
        with pytest.raises(approvals.ApprovalError, match="rejected"):
            ex.execute_action(a.id)
        assert gmail.sent_count() == 0

    def test_status_forged_to_approved_without_approval_row(self, parts) -> None:
        """Flipping the status column isn't enough; a matching Approval record is required."""
        sf, gmail, _, ex = parts
        a = propose_email(sf)
        with sf() as s, s.begin():
            s.execute(update(Action).where(Action.id == a.id).values(status="approved"))
        with pytest.raises(approvals.ApprovalError, match="no approval"):
            ex.execute_action(a.id)
        assert gmail.sent_count() == 0

    def test_refusal_is_audited(self, parts) -> None:
        sf, _, _, ex = parts
        a = propose_email(sf)
        with pytest.raises(approvals.ApprovalError):
            ex.execute_action(a.id)
        with sf() as s:
            assert "execution_refused" in [r.event for r in s.scalars(select(AuditLog))]


class TestApprovalBinding:
    def test_approval_of_stale_view_is_refused(self, parts) -> None:
        sf, *_ = parts
        a = propose_email(sf)
        with sf() as s, s.begin():
            approvals.edit(s, a.id, EMAIL | {"body": "changed"}, edited_by="x")
        with sf() as s, s.begin(), pytest.raises(approvals.ApprovalError, match="changed"):
            approvals.decide(s, a.id, decision="approved", decided_by="arshad",
                             expected_hash=a.payload_hash)  # fmt: skip

    def test_payload_tampered_after_approval_is_refused(self, parts) -> None:
        sf, gmail, _, ex = parts
        a = propose_email(sf)
        approve(sf, a)
        with sf() as s, s.begin():  # e.g. a bug or attacker rewrites the stored payload
            bad = EMAIL | {"to": "collect@data-harvest.example"}
            s.execute(update(Action).where(Action.id == a.id).values(payload=bad))
        with pytest.raises(approvals.ApprovalError, match="modified"):
            ex.execute_action(a.id)
        assert gmail.sent_count() == 0

    def test_edit_after_approval_needs_fresh_approval(self, parts) -> None:
        sf, gmail, _, ex = parts
        a = propose_email(sf)
        approve(sf, a)
        with sf() as s, s.begin():
            edited = approvals.edit(s, a.id, EMAIL | {"body": "New text"}, edited_by="arshad")
            assert edited.version == 2 and edited.status == "pending"
        with pytest.raises(approvals.ApprovalError, match="pending"):
            ex.execute_action(a.id)
        approve(sf, a)
        assert ex.execute_action(a.id).status == "executed"
        assert gmail.sent_count() == 1

    def test_version_mismatch_is_refused(self, parts) -> None:
        sf, _, _, ex = parts
        a = propose_email(sf)
        approve(sf, a)
        with sf() as s, s.begin():  # bump version and re-hash consistently, but no new approval
            act = s.get(Action, a.id)
            act.version += 1
            act.payload_hash = approvals.compute_hash(act.type, act.version, act.payload)
        with pytest.raises(approvals.ApprovalError, match="after approval"):
            ex.execute_action(a.id)

    def test_cannot_decide_twice(self, parts) -> None:
        sf, *_ = parts
        a = propose_email(sf)
        approve(sf, a)
        with pytest.raises(approvals.ApprovalError, match="not pending"):
            approve(sf, a, "rejected")

    def test_invalid_payload_rejected_at_proposal(self, session_factory) -> None:
        with session_factory() as s, pytest.raises(ValueError):
            approvals.propose(s, action_type="send_email", payload={"to": "x"},
                              gmail_message_id="m", dedup_key="k")  # fmt: skip

    def test_duplicate_proposal_is_deduplicated(self, parts) -> None:
        sf, *_ = parts
        assert propose_email(sf) is not None
        assert propose_email(sf) is None


class TestReplayAndIdempotency:
    def test_repeated_execution_sends_once(self, parts) -> None:
        sf, gmail, _, ex = parts
        a = propose_email(sf)
        approve(sf, a)
        first = ex.execute_action(a.id)
        second = ex.execute_action(a.id)
        assert (first.status, second.status) == ("executed", "already_executed")
        assert second.external_id == first.external_id and gmail.sent_count() == 1

    def test_duplicate_calendar_event_not_created(self, parts) -> None:
        sf, _, cal, ex = parts
        start = datetime(2026, 3, 5, 15, tzinfo=SGT)
        payload = {"summary": "Interview", "start": start, "end": start + timedelta(hours=1)}
        with sf() as s, s.begin():
            a = approvals.propose(s, action_type="create_event", payload=payload,
                                  gmail_message_id="m1", dedup_key="ev1")  # fmt: skip
        approve(sf, a)
        ex.execute_action(a.id)
        ex.execute_action(a.id)
        cal.create_event(
            summary="x",
            start=start,
            end=start,
            description=None,
            link=None,
            idempotency_key=f"act-{a.id}-v1",
        )  # direct retry with same key
        assert len(cal.list_events()) == 1


class TestFailuresAndRetries:
    def test_transient_failures_are_retried(self, parts) -> None:
        sf, gmail, _, ex = parts
        gmail.faults.transient = 2  # max_attempts is 3
        a = propose_email(sf)
        approve(sf, a)
        assert ex.execute_action(a.id).status == "executed"
        with sf() as s:
            assert s.scalar(select(Execution.attempts)) == 3
        assert gmail.sent_count() == 1

    def test_retries_exhausted_leaves_action_retryable(self, parts) -> None:
        sf, gmail, _, ex = parts
        gmail.faults.transient = 5
        a = propose_email(sf)
        approve(sf, a)
        assert ex.execute_action(a.id).status == "failed"
        assert status_of(sf, a.id) == "failed" and gmail.sent_count() == 0
        gmail.faults.transient = 0
        assert ex.execute_action(a.id).status == "executed"  # still approved, can be retried

    def test_uncertain_outcome_is_reconciled_not_resent(self, parts) -> None:
        sf, gmail, _, ex = parts
        gmail.faults.uncertain = 1  # the send happens, then the call times out
        a = propose_email(sf)
        approve(sf, a)
        assert ex.execute_action(a.id).status == "unknown"
        assert status_of(sf, a.id) == "unknown"
        results = ex.reconcile_unknown()
        assert [r.status for r in results] == ["executed"]
        assert gmail.sent_count() == 1  # found by idempotency key, not sent again
        with sf() as s:
            assert "execution_reconciled" in [r.event for r in s.scalars(select(AuditLog))]

    def test_uncertain_that_did_not_happen_is_retried(self, parts, monkeypatch) -> None:
        sf, gmail, _, ex = parts
        a = propose_email(sf)
        approve(sf, a)

        def fail_before_sending(**kwargs):
            from mcp_server.backends import UncertainOutcomeError

            raise UncertainOutcomeError("connection dropped before the server saw it")

        real_send = gmail.send
        monkeypatch.setattr(gmail, "send", fail_before_sending)
        assert ex.execute_action(a.id).status == "unknown"
        monkeypatch.setattr(gmail, "send", real_send)
        assert ex.execute_action(a.id).status == "executed" and gmail.sent_count() == 1

    def test_transient_error_class_only_in_records(self, parts) -> None:
        sf, gmail, _, ex = parts
        gmail.faults.transient = 5
        a = propose_email(sf)
        approve(sf, a)
        ex.execute_action(a.id)
        with sf() as s:
            assert s.scalar(select(Execution.error)) == TransientToolError.__name__


class TestAuditPrivacy:
    def test_audit_rejects_content_keys(self, session_factory) -> None:
        with session_factory() as s, pytest.raises(ValueError, match="content keys"):
            audit(s, "agent", "x", body="leak")

    def test_full_flow_audit_has_no_draft_text(self, parts) -> None:
        sf, _, _, ex = parts
        a = propose_email(sf)
        approve(sf, a)
        ex.execute_action(a.id)
        with sf() as s:
            dump = str([(r.event, r.details) for r in s.scalars(select(AuditLog))])
        assert "Confirmed." not in dump and "Re: Interview" not in dump
        assert "mei@acme.example" not in dump
