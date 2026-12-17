"""Phase 2: tracker state machine, enforced in code."""

from __future__ import annotations

import pytest
from sqlalchemy import select

from agent.schemas import Label
from db import tracker
from db.models import Application, ApplicationEvent, AuditLog


def apply(s, label, msg, company="Acme Robotics", role="AI Engineer Intern"):
    return tracker.apply_update(s, company=company, role=role, label=label,
                                gmail_message_id=msg, actor="test")  # fmt: skip


def status(s):
    return s.scalar(select(Application.status))


class TestStateMachine:
    def test_forward_progression(self, session_factory) -> None:
        with session_factory() as s, s.begin():
            assert apply(s, Label.APPLIED, "m1").outcome == "created"
            assert apply(s, Label.ONLINE_ASSESSMENT, "m2").outcome == "applied"
            assert apply(s, Label.INTERVIEW, "m3").outcome == "applied"
            assert apply(s, Label.OFFER, "m4").outcome == "applied"
            assert status(s) == "offer"

    def test_late_older_email_does_not_regress(self, session_factory) -> None:
        with session_factory() as s, s.begin():
            apply(s, Label.INTERVIEW, "m1")
            r = apply(s, Label.APPLIED, "m0-late")
            assert r.outcome == "blocked" and status(s) == "interview"

    def test_rejection_is_terminal_for_lower_states(self, session_factory) -> None:
        with session_factory() as s, s.begin():
            apply(s, Label.APPLIED, "m1")
            apply(s, Label.REJECTION, "m2")
            assert apply(s, Label.ONLINE_ASSESSMENT, "m3").outcome == "blocked"
            assert status(s) == "rejected"

    def test_rejected_to_interview_needs_a_new_email(self, session_factory) -> None:
        with session_factory() as s, s.begin():
            apply(s, Label.REJECTION, "m1")
            # The same email can't move it anywhere a second time...
            assert apply(s, Label.REJECTION, "m1").outcome == "duplicate"
            # ...but a new interview email reopens it, recorded as such.
            assert apply(s, Label.INTERVIEW, "m2").outcome == "reopened"
            assert status(s) == "interview"

    def test_offer_can_be_withdrawn(self, session_factory) -> None:
        with session_factory() as s, s.begin():
            apply(s, Label.OFFER, "m1")
            assert apply(s, Label.REJECTION, "m2").outcome == "applied"

    def test_reprocessing_same_email_is_noop(self, session_factory) -> None:
        with session_factory() as s, s.begin():
            apply(s, Label.APPLIED, "m1")
            apply(s, Label.INTERVIEW, "m2")
            assert apply(s, Label.INTERVIEW, "m2").outcome == "duplicate"
            assert len(list(s.scalars(select(ApplicationEvent)))) == 2

    @pytest.mark.parametrize(
        "current,new,ok",
        [(None, "rejected", True), ("offer", "interview", False), ("interview", "interview", True),
         ("rejected", "applied", False), ("rejected", "offer", True)],
    )  # fmt: skip
    def test_transition_table(self, current, new, ok) -> None:
        assert tracker.is_allowed(current, new) is ok


class TestIdentity:
    def test_company_name_variants_match(self, session_factory) -> None:
        with session_factory() as s, s.begin():
            apply(s, Label.APPLIED, "m1", company="Acme Robotics Pte. Ltd.")
            r = apply(s, Label.INTERVIEW, "m2", company="ACME Robotics")
            assert r.outcome == "applied"
            assert len(list(s.scalars(select(Application)))) == 1

    def test_different_roles_are_separate(self, session_factory) -> None:
        with session_factory() as s, s.begin():
            apply(s, Label.APPLIED, "m1", role="AI Engineer Intern")
            apply(s, Label.APPLIED, "m2", role="Data Science Intern")
            assert len(list(s.scalars(select(Application)))) == 2

    def test_every_update_is_audited(self, session_factory) -> None:
        with session_factory() as s, s.begin():
            apply(s, Label.APPLIED, "m1")
            apply(s, Label.APPLIED, "m0")  # applied -> applied is allowed (another confirmation)
            events = [a.event for a in s.scalars(select(AuditLog))]
            assert events == ["tracker_update", "tracker_update"]
