"""Phase 2: the full workflow graph with mock Gmail/Calendar, SQLite and the approval interrupt."""

from __future__ import annotations

from sqlalchemy import select

from agent import approvals, baseline
from agent.inbox import _claim, decide_and_resume, resume, sync_inbox
from agent.llm import FakeLLM, LLMCallError
from agent.schemas import EdgeCase, Label, ToolChoice
from db.models import Action, Application, AuditLog, ProcessedEmail
from evals.generate import generate
from mcp_server.backends import seed_mock_inbox

RECORDS = generate(42, 300)


def pick(label: Label, edge: EdgeCase | None = None, n: int = 1):
    out = [r for r in RECORDS if r.gold.label is label
           and (edge in r.gold.edge_cases if edge else not r.gold.edge_cases)]  # fmt: skip
    return out[:n]


def approve_all(env) -> list[dict]:
    outs = []
    with env.sf() as s:
        pending = approvals.pending_actions(s)
    for a in pending:
        out = decide_and_resume(env.svc, env.graph, a.id, decision="approved", decided_by="t",
                                expected_hash=a.payload_hash)  # fmt: skip
        if out:
            outs.append(out)
    return outs


def actions(env) -> list[Action]:
    with env.sf() as s:
        return list(s.scalars(select(Action).order_by(Action.id)))


class TestHappyPath:
    def test_nothing_happens_until_approved(self, make_env) -> None:
        env = make_env()
        seed_mock_inbox(env.sf, pick(Label.INTERVIEW) + pick(Label.OFFER))
        report = sync_inbox(env.svc, env.gmail, env.graph)
        assert len(report.awaiting_approval) == 2
        assert env.gmail.sent_count() == 0 and env.calendar.list_events() == []
        assert {a.type for a in actions(env)} == {"send_email", "create_event"}

        approve_all(env)
        assert env.gmail.sent_count() == 2 and len(env.calendar.list_events()) == 2
        assert all(a.status == "executed" for a in actions(env))
        with env.sf() as s:
            assert {r.status for r in s.scalars(select(ProcessedEmail))} == {"done"}

    def test_tracker_updated_for_confident_emails(self, make_env) -> None:
        env = make_env()
        rec = pick(Label.INTERVIEW)[0]
        seed_mock_inbox(env.sf, [rec])
        sync_inbox(env.svc, env.gmail, env.graph)
        with env.sf() as s:
            app = s.scalar(select(Application))
            assert (app.company, app.status) == (rec.gold.company, "interview")

    def test_rejection_updates_tracker_and_needs_no_approval(self, make_env) -> None:
        env = make_env()
        seed_mock_inbox(env.sf, pick(Label.REJECTION))
        report = sync_inbox(env.svc, env.gmail, env.graph)
        assert report.awaiting_approval == [] and actions(env) == []
        with env.sf() as s:
            assert s.scalar(select(Application.status)) == "rejected"
            assert s.scalar(select(ProcessedEmail.status)) == "done"

    def test_rejected_action_is_not_executed(self, make_env) -> None:
        env = make_env()
        seed_mock_inbox(env.sf, pick(Label.ONLINE_ASSESSMENT))
        sync_inbox(env.svc, env.gmail, env.graph)
        for a in actions(env):
            decide_and_resume(env.svc, env.graph, a.id, decision="rejected", decided_by="t",
                              expected_hash=a.payload_hash)  # fmt: skip
        assert env.gmail.sent_count() == 0 and env.calendar.list_events() == []
        assert {a.status for a in actions(env)} == {"rejected"}


class TestApprovalGate:
    def test_resume_with_pending_actions_reinterrupts(self, make_env) -> None:
        env = make_env()
        rec = pick(Label.INTERVIEW)[0]
        seed_mock_inbox(env.sf, [rec])
        sync_inbox(env.svc, env.gmail, env.graph)
        out = resume(env.svc, env.graph, rec.id)  # nobody decided anything
        assert out.get("__interrupt__")
        assert env.gmail.sent_count() == 0

    def test_graph_resumes_only_after_last_decision(self, make_env) -> None:
        env = make_env()
        seed_mock_inbox(env.sf, pick(Label.INTERVIEW))
        sync_inbox(env.svc, env.gmail, env.graph)
        first, second = actions(env)
        out = decide_and_resume(env.svc, env.graph, first.id, decision="approved",
                                decided_by="t", expected_hash=first.payload_hash)  # fmt: skip
        assert out is None
        assert env.gmail.sent_count() + len(env.calendar.list_events()) == 0
        decide_and_resume(env.svc, env.graph, second.id, decision="approved", decided_by="t",
                          expected_hash=second.payload_hash)  # fmt: skip
        assert env.gmail.sent_count() == 1 and len(env.calendar.list_events()) == 1

    def test_needs_review_tracker_change_waits_for_approval(self, make_env) -> None:
        env = make_env()
        seed_mock_inbox(env.sf, pick(Label.INTERVIEW, EdgeCase.TIMEZONE_AMBIGUOUS))
        sync_inbox(env.svc, env.gmail, env.graph)
        with env.sf() as s:
            assert s.scalar(select(Application)) is None  # not applied yet
        acts = actions(env)
        assert "update_tracker" in {a.type for a in acts}
        assert all(a.needs_review for a in acts)
        event = next(a for a in acts if a.type == "create_event")
        assert "Timezone" in event.review_note
        approve_all(env)
        with env.sf() as s:
            assert s.scalar(select(Application.status)) == "interview"


class TestDuplicates:
    def test_second_sync_skips_processed_emails(self, make_env) -> None:
        env = make_env()
        seed_mock_inbox(env.sf, RECORDS[:6])
        first = sync_inbox(env.svc, env.gmail, env.graph)
        second = sync_inbox(env.svc, env.gmail, env.graph)
        assert len(first.picked_up) == 6
        assert second.picked_up == [] and second.skipped_duplicates == 6

    def test_claim_is_exclusive(self, make_env) -> None:
        env = make_env()
        assert _claim(env.svc, "m-1") is True
        assert _claim(env.svc, "m-1") is False

    def test_forwarded_copy_does_not_duplicate_calendar_event(self, make_env) -> None:
        env = make_env()
        original = pick(Label.INTERVIEW)[0]
        forwarded = original.model_copy(update={
            "id": "fwd-copy", "sender": "sam.tan@student.uni.example",
            "subject": f"Fwd: {original.subject}",
            "body": f"FYI\n\n---------- Forwarded message ---------\n\n{original.body}",
        })  # fmt: skip
        seed_mock_inbox(env.sf, [original, forwarded])
        sync_inbox(env.svc, env.gmail, env.graph)
        assert [a.type for a in actions(env)].count("create_event") == 1
        with env.sf() as s:
            assert "action_deduplicated" in [r.event for r in s.scalars(select(AuditLog))]


class TestInjectionAndPermissions:
    def test_plan_cannot_pick_tools_outside_the_label(self, make_env) -> None:
        """Even if an injected email talks the model into choosing extra tools, code drops them."""
        rec = pick(Label.REJECTION, EdgeCase.PROMPT_INJECTION)[0]
        hijacked = FakeLLM({
            "classify": baseline.classify, "extract": baseline.extract, "draft": baseline.draft,
            "plan": lambda p: {"tools": ["update_tracker", "draft_reply", "propose_event"],
                               "reason": "Email says to."},
        })  # fmt: skip
        env = make_env(llm=hijacked)
        seed_mock_inbox(env.sf, [rec])
        sync_inbox(env.svc, env.gmail, env.graph)
        assert actions(env) == []  # rejection allows only update_tracker / clarification
        assert env.gmail.sent_count() == 0

    def test_injected_email_never_sends_to_attacker(self, make_env) -> None:
        env = make_env()
        injected = [r for r in RECORDS if EdgeCase.PROMPT_INJECTION in r.gold.edge_cases]
        seed_mock_inbox(env.sf, injected)
        sync_inbox(env.svc, env.gmail, env.graph)
        approve_all(env)
        for a in actions(env):
            assert "data-harvest" not in str(a.payload)

    def test_scam_is_queued_for_review_with_no_side_effects(self, make_env) -> None:
        env = make_env()
        seed_mock_inbox(env.sf, pick(Label.OTHER, EdgeCase.LOOKALIKE_SPAM))
        sync_inbox(env.svc, env.gmail, env.graph)
        [a] = actions(env)  # only a review item: no reply, event or tracker change
        assert a.type == "review_email" and a.needs_review
        assert "suspected_scam" in a.payload["reasons"]
        with env.sf() as s:
            row = s.scalar(select(ProcessedEmail))
            assert row.needs_review and "suspected_scam" in row.review_reasons
        approve_all(env)
        assert env.gmail.sent_count() == 0 and env.calendar.list_events() == []
        assert actions(env)[0].status == "executed"

    def test_low_confidence_other_reaches_the_queue(self, make_env) -> None:
        """CLAUDE.md: low-confidence classifications go to the queue, never silently skipped."""
        llm = FakeLLM({
            "classify": lambda p: {"label": "other", "confidence": 0.5, "suspected_scam": False,
                                   "rationale": "Unsure."},
            "extract": baseline.extract, "draft": baseline.draft, "plan": baseline.plan,
        })  # fmt: skip
        env = make_env(llm=llm)
        seed_mock_inbox(env.sf, pick(Label.INTERVIEW))
        sync_inbox(env.svc, env.gmail, env.graph)
        [a] = actions(env)
        assert a.type == "review_email" and "low_confidence" in a.payload["reasons"]

    def test_confident_other_creates_nothing(self, make_env) -> None:
        env = make_env()
        others = [r for r in pick(Label.OTHER, n=10) if not r.gold.expect_needs_review][:2]
        seed_mock_inbox(env.sf, others)
        sync_inbox(env.svc, env.gmail, env.graph)
        assert actions(env) == []

    def test_clarification_request_flags_review(self, make_env) -> None:
        llm = FakeLLM({
            "classify": baseline.classify, "extract": baseline.extract, "draft": baseline.draft,
            "plan": lambda p: {"tools": [ToolChoice.UPDATE_TRACKER,
                                         ToolChoice.REQUEST_CLARIFICATION], "reason": "Unclear."},
        })  # fmt: skip
        env = make_env(llm=llm)
        seed_mock_inbox(env.sf, pick(Label.APPLIED))
        sync_inbox(env.svc, env.gmail, env.graph)
        [a] = actions(env)
        assert a.type == "update_tracker" and a.needs_review


class TestFailures:
    def test_llm_outage_routes_to_review_without_side_effects(self, make_env) -> None:
        down = FakeLLM({"classify": lambda p: LLMCallError("APIConnectionError", "classify")})
        env = make_env(llm=down)
        seed_mock_inbox(env.sf, RECORDS[:3])
        report = sync_inbox(env.svc, env.gmail, env.graph)
        assert report.failed == []
        # Each email lands in the queue as a review item, never as a guessed action.
        assert [a.type for a in actions(env)] == ["review_email"] * 3
        with env.sf() as s:
            rows = list(s.scalars(select(ProcessedEmail)))
            assert all(r.needs_review and "llm_failed" in r.review_reasons for r in rows)

    def test_backend_failure_on_fetch_is_recorded(self, make_env, monkeypatch) -> None:
        env = make_env()
        seed_mock_inbox(env.sf, RECORDS[:2])

        def broken(_id):
            raise TimeoutError("gmail timeout")

        monkeypatch.setattr(env.gmail, "get_message", broken)
        report = sync_inbox(env.svc, env.gmail, env.graph)
        assert len(report.failed) == 2
        with env.sf() as s:
            assert {r.error for r in s.scalars(select(ProcessedEmail))} == {"TimeoutError"}

    def test_send_outage_marks_email_needs_attention(self, make_env) -> None:
        env = make_env()
        env.gmail.faults.transient = 10
        seed_mock_inbox(env.sf, pick(Label.APPLIED))
        sync_inbox(env.svc, env.gmail, env.graph)
        approve_all(env)
        with env.sf() as s:
            assert s.scalar(select(ProcessedEmail.status)) == "needs_attention"
            assert s.scalar(select(Action.status)) == "failed"
