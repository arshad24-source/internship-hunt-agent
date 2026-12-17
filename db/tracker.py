"""Application tracker: identity, and a fixed status state machine enforced in code.

Rules:
- Every change is caused by one email; the same email can't change an application twice.
- Normal flow only moves forward: applied -> online_assessment -> interview -> offer.
  A late-arriving older email (e.g. "application received" after an interview invite) is blocked,
  so the tracker never regresses.
- `rejected` is terminal, except that a *new* interview or offer email reopens the application
  (companies do reconsider). That path is recorded as "reopened" and flagged for review.
- An offer can still become rejected (offer withdrawn).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from agent.schemas import Label
from db.audit import audit
from db.models import Application, ApplicationEvent

STATUS_FOR_LABEL: dict[Label, str] = {
    Label.APPLIED: "applied",
    Label.ONLINE_ASSESSMENT: "online_assessment",
    Label.INTERVIEW: "interview",
    Label.OFFER: "offer",
    Label.REJECTION: "rejected",
}

_RANK = {"applied": 1, "online_assessment": 2, "interview": 3, "offer": 4}

# Explicit table of allowed transitions (from -> set of to). None = new application.
ALLOWED: dict[str | None, set[str]] = {
    None: {"applied", "online_assessment", "interview", "offer", "rejected"},
    "applied": {"applied", "online_assessment", "interview", "offer", "rejected"},
    "online_assessment": {"online_assessment", "interview", "offer", "rejected"},
    "interview": {"interview", "offer", "rejected"},  # repeated interviews = next round
    "offer": {"offer", "rejected"},
    "rejected": {"interview", "offer"},  # reopening only, see module docstring
}


def normalize_key(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(pte|ltd|inc|llc|corp|co|limited|the)\b\.?", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def is_allowed(current: str | None, new: str) -> bool:
    return new in ALLOWED.get(current, set())


@dataclass(frozen=True)
class TrackerResult:
    application_id: int
    outcome: str  # created | applied | blocked | reopened | duplicate
    from_status: str | None
    to_status: str


def find_application(session: Session, company: str, role: str) -> Application | None:
    return session.scalar(
        select(Application).where(
            Application.company_key == normalize_key(company),
            Application.role_key == normalize_key(role),
        )
    )


def apply_update(
    session: Session,
    *,
    company: str,
    role: str,
    label: Label,
    gmail_message_id: str,
    actor: str,
    deadline: datetime | None = None,
    interview_at: datetime | None = None,
) -> TrackerResult:
    """Apply one email's status update. Deterministic and idempotent per (application, email)."""
    to_status = STATUS_FOR_LABEL[label]
    app = find_application(session, company, role)
    created = app is None
    if app is None:
        app = Application(
            company=company,
            role=role,
            company_key=normalize_key(company),
            role_key=normalize_key(role),
            status=to_status,
        )
        session.add(app)
        session.flush()

    existing = session.scalar(
        select(ApplicationEvent).where(
            ApplicationEvent.application_id == app.id,
            ApplicationEvent.gmail_message_id == gmail_message_id,
        )
    )
    if existing is not None:
        return TrackerResult(app.id, "duplicate", existing.from_status, existing.to_status)

    from_status = None if created else app.status
    if created:
        outcome = "created"
    elif not is_allowed(from_status, to_status):
        outcome = "blocked"
    elif from_status == "rejected":
        outcome = "reopened"
    else:
        outcome = "applied"

    if outcome != "blocked":
        app.status = to_status
        app.last_gmail_message_id = gmail_message_id
        if deadline is not None:
            app.next_deadline = deadline
        if interview_at is not None:
            app.interview_at = interview_at

    session.add(
        ApplicationEvent(
            application_id=app.id,
            gmail_message_id=gmail_message_id,
            from_status=from_status,
            to_status=to_status,
            outcome=outcome,
        )
    )
    audit(
        session,
        actor,
        "tracker_update",
        gmail_message_id=gmail_message_id,
        application_id=app.id,
        outcome=outcome,
        from_status=from_status,
        to_status=to_status,
    )
    session.flush()
    return TrackerResult(app.id, outcome, from_status, to_status)
