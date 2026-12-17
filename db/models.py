"""SQLAlchemy models. Portable across Postgres (real runs) and SQLite (tests).

Tracker, approval and audit tables never store email bodies: they hold Gmail message ids and
the agent's conclusions. Only the mock_* tables (fake mailbox/calendar for tests and demo mode)
contain message text, and that text is synthetic.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON, list[Any]: JSON}


class _Timestamps:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


# --- Processing state --------------------------------------------------------------------------


class ProcessedEmail(_Timestamps, Base):
    """One row per Gmail message the agent has picked up. The unique id prevents reprocessing."""

    __tablename__ = "processed_emails"

    id: Mapped[int] = mapped_column(primary_key=True)
    gmail_message_id: Mapped[str] = mapped_column(String(128), unique=True)
    graph_thread_id: Mapped[str] = mapped_column(String(160), unique=True)
    status: Mapped[str] = mapped_column(String(32), default="processing")
    label: Mapped[str | None] = mapped_column(String(32))
    confidence: Mapped[float | None]
    company: Mapped[str | None] = mapped_column(String(120))
    role: Mapped[str | None] = mapped_column(String(160))
    needs_review: Mapped[bool] = mapped_column(Boolean, default=False)
    review_reasons: Mapped[list[Any]] = mapped_column(default=list)
    error: Mapped[str | None] = mapped_column(String(500))


# --- Tracker -----------------------------------------------------------------------------------


class Application(_Timestamps, Base):
    __tablename__ = "applications"
    __table_args__ = (UniqueConstraint("company_key", "role_key"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    company: Mapped[str] = mapped_column(String(120))
    role: Mapped[str] = mapped_column(String(160))
    company_key: Mapped[str] = mapped_column(String(120))
    role_key: Mapped[str] = mapped_column(String(160))
    status: Mapped[str] = mapped_column(String(32))
    last_gmail_message_id: Mapped[str | None] = mapped_column(String(128))
    next_deadline: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    interview_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    events: Mapped[list[ApplicationEvent]] = relationship(
        back_populates="application", order_by="ApplicationEvent.id"
    )


class ApplicationEvent(Base):
    """Status history. One row per (application, email), so reprocessing is a no-op."""

    __tablename__ = "application_events"
    __table_args__ = (UniqueConstraint("application_id", "gmail_message_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    application_id: Mapped[int] = mapped_column(ForeignKey("applications.id"))
    gmail_message_id: Mapped[str] = mapped_column(String(128))
    from_status: Mapped[str | None] = mapped_column(String(32))
    to_status: Mapped[str] = mapped_column(String(32))
    outcome: Mapped[str] = mapped_column(String(32))  # applied | blocked | reopened
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    application: Mapped[Application] = relationship(back_populates="events")


# --- Actions, approvals, executions ------------------------------------------------------------


class Action(_Timestamps, Base):
    """A proposed side effect. Nothing executes without a matching Approval."""

    __tablename__ = "actions"

    id: Mapped[int] = mapped_column(primary_key=True)
    gmail_message_id: Mapped[str] = mapped_column(String(128), index=True)
    application_id: Mapped[int | None] = mapped_column(ForeignKey("applications.id"))
    type: Mapped[str] = mapped_column(String(32))  # send_email | create_event | update_tracker
    payload: Mapped[dict[str, Any]]
    version: Mapped[int] = mapped_column(Integer, default=1)
    payload_hash: Mapped[str] = mapped_column(String(64))
    # pending | approved | rejected | executing | executed | failed | unknown
    status: Mapped[str] = mapped_column(String(16), default="pending")
    dedup_key: Mapped[str] = mapped_column(String(300), unique=True)
    needs_review: Mapped[bool] = mapped_column(Boolean, default=False)
    review_note: Mapped[str | None] = mapped_column(String(300))


class Approval(Base):
    """A human decision, bound to the exact payload hash and version it was made on."""

    __tablename__ = "approvals"

    id: Mapped[int] = mapped_column(primary_key=True)
    action_id: Mapped[int] = mapped_column(ForeignKey("actions.id"), index=True)
    version: Mapped[int]
    payload_hash: Mapped[str] = mapped_column(String(64))
    decision: Mapped[str] = mapped_column(String(16))  # approved | rejected
    decided_by: Mapped[str] = mapped_column(String(120))
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Execution(_Timestamps, Base):
    """Persistent record of an external call, keyed by an idempotency key."""

    __tablename__ = "executions"

    id: Mapped[int] = mapped_column(primary_key=True)
    action_id: Mapped[int] = mapped_column(ForeignKey("actions.id"), index=True)
    idempotency_key: Mapped[str] = mapped_column(String(120), unique=True)
    status: Mapped[str] = mapped_column(String(16))  # started | succeeded | failed | unknown
    external_id: Mapped[str | None] = mapped_column(String(200))
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(String(300))  # error class + short text, no content


class AuditLog(Base):
    """Append-only. Details hold ids, hashes and statuses, never email content."""

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    actor: Mapped[str] = mapped_column(String(120))  # agent | system | human:<name>
    event: Mapped[str] = mapped_column(String(64))
    gmail_message_id: Mapped[str | None] = mapped_column(String(128))
    action_id: Mapped[int | None]
    details: Mapped[dict[str, Any]] = mapped_column(default=dict)


class LLMSpend(Base):
    """Per-UTC-day LLM spend, used to enforce the demo's hard daily cap across restarts."""

    __tablename__ = "llm_spend"

    day: Mapped[str] = mapped_column(String(10), primary_key=True)  # YYYY-MM-DD (UTC)
    usd: Mapped[float] = mapped_column(default=0.0)
    calls: Mapped[int] = mapped_column(Integer, default=0)


# --- Mock Google services (tests and demo mode only) -------------------------------------------


class MockMessage(Base):
    __tablename__ = "mock_messages"

    gmail_message_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    thread_id: Mapped[str] = mapped_column(String(128))
    sender: Mapped[str] = mapped_column(String(200))
    to: Mapped[str] = mapped_column(String(200))
    subject: Mapped[str] = mapped_column(String(500))
    body: Mapped[str] = mapped_column(Text)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class MockSentMessage(Base):
    __tablename__ = "mock_sent_messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    idempotency_key: Mapped[str] = mapped_column(String(120), unique=True)
    message_id: Mapped[str] = mapped_column(String(200), unique=True)
    to: Mapped[str] = mapped_column(String(200))
    subject: Mapped[str] = mapped_column(String(500))
    body: Mapped[str] = mapped_column(Text)
    in_reply_to: Mapped[str | None] = mapped_column(String(128))
    sent_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class MockCalendarEvent(Base):
    __tablename__ = "mock_calendar_events"

    event_id: Mapped[str] = mapped_column(String(120), primary_key=True)
    summary: Mapped[str] = mapped_column(String(300))
    start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    description: Mapped[str | None] = mapped_column(Text)
    link: Mapped[str | None] = mapped_column(String(500))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
