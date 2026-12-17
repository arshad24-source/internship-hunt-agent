"""Gmail and Calendar interfaces, plus DB-backed mocks used in tests and demo mode.

Phase 5 adds real Google implementations of the same Protocols. Note what's absent on purpose:
no delete, archive or label operations exist anywhere (CLAUDE.md rule).

Idempotency: every side-effecting call takes an idempotency key. The mocks (and the real
implementations) can look an earlier call up by that key, so an uncertain outcome (e.g. a timeout
after the request reached the server) is reconciled instead of blindly retried.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from agent.schemas import EmailRecord
from db.models import MockCalendarEvent, MockMessage, MockSentMessage
from db.session import as_aware


class ToolError(Exception):
    """Base for backend failures. Messages never include email content."""


class TransientToolError(ToolError):
    """Failed before taking effect (e.g. 503, rate limit). Safe to retry."""


class UncertainOutcomeError(ToolError):
    """Unknown whether it took effect (e.g. timeout after sending). Reconcile before retrying."""


class GmailBackend(Protocol):
    def list_message_ids(self) -> list[str]: ...
    def get_message(self, message_id: str) -> EmailRecord: ...
    def send(
        self, *, to: str, subject: str, body: str, in_reply_to: str | None,
        thread_id: str | None, idempotency_key: str,
    ) -> str: ...  # fmt: skip
    def find_sent(self, idempotency_key: str) -> str | None: ...


class CalendarBackend(Protocol):
    def create_event(
        self, *, summary: str, start: datetime, end: datetime, description: str | None,
        link: str | None, idempotency_key: str,
    ) -> str: ...  # fmt: skip
    def find_event(self, idempotency_key: str) -> str | None: ...
    def list_events(self) -> list[dict]: ...


@dataclass
class Faults:
    """Test hooks: make the next N calls fail in a specific way."""

    transient: int = 0  # raise TransientToolError before doing anything
    uncertain: int = 0  # do the work, then raise UncertainOutcomeError

    def before(self) -> None:
        if self.transient > 0:
            self.transient -= 1
            raise TransientToolError("simulated transient failure")

    def after(self) -> None:
        if self.uncertain > 0:
            self.uncertain -= 1
            raise UncertainOutcomeError("simulated timeout after the request was accepted")


def event_id_for(idempotency_key: str) -> str:
    """Deterministic event id. Google Calendar accepts client-chosen ids (base32hex, 5-1024
    chars), so creating the same event twice is rejected by the server itself."""
    return hashlib.sha256(idempotency_key.encode()).hexdigest()[:40]  # hex ⊂ base32hex


def message_id_for(idempotency_key: str) -> str:
    """Deterministic RFC 822 Message-ID, so a sent message can be found again by key."""
    return f"<{hashlib.sha256(idempotency_key.encode()).hexdigest()[:32]}@hunt-agent.local>"


class MockGmail:
    def __init__(self, session_factory: sessionmaker[Session], faults: Faults | None = None):
        self._sf = session_factory
        self.faults = faults or Faults()

    def list_message_ids(self) -> list[str]:
        with self._sf() as s:
            rows = s.scalars(select(MockMessage.gmail_message_id).order_by(MockMessage.received_at))
            return list(rows)

    def get_message(self, message_id: str) -> EmailRecord:
        with self._sf() as s:
            m = s.get(MockMessage, message_id)
            if m is None:
                raise ToolError(f"message {message_id} not found")
            return EmailRecord.model_validate({
                "id": m.gmail_message_id, "from": m.sender, "to": m.to, "subject": m.subject,
                "body": m.body, "received_at": as_aware(m.received_at),
            })  # fmt: skip

    def send(self, *, to, subject, body, in_reply_to, thread_id, idempotency_key) -> str:
        self.faults.before()
        with self._sf() as s, s.begin():
            existing = s.scalar(
                select(MockSentMessage).where(MockSentMessage.idempotency_key == idempotency_key)
            )
            if existing is None:  # like a real server de-duplicating on Message-ID
                existing = MockSentMessage(
                    idempotency_key=idempotency_key, message_id=message_id_for(idempotency_key),
                    to=to, subject=subject, body=body, in_reply_to=in_reply_to,
                )  # fmt: skip
                s.add(existing)
            message_id = existing.message_id
        self.faults.after()
        return message_id

    def find_sent(self, idempotency_key: str) -> str | None:
        with self._sf() as s:
            return s.scalar(
                select(MockSentMessage.message_id).where(
                    MockSentMessage.idempotency_key == idempotency_key
                )
            )

    def sent_count(self) -> int:
        with self._sf() as s:
            return len(list(s.scalars(select(MockSentMessage.id))))


class MockCalendar:
    def __init__(self, session_factory: sessionmaker[Session], faults: Faults | None = None):
        self._sf = session_factory
        self.faults = faults or Faults()

    def create_event(self, *, summary, start, end, description, link, idempotency_key) -> str:
        self.faults.before()
        event_id = event_id_for(idempotency_key)
        with self._sf() as s, s.begin():
            if s.get(MockCalendarEvent, event_id) is None:
                s.add(MockCalendarEvent(event_id=event_id, summary=summary, start=start, end=end,
                                        description=description, link=link))  # fmt: skip
        self.faults.after()
        return event_id

    def find_event(self, idempotency_key: str) -> str | None:
        event_id = event_id_for(idempotency_key)
        with self._sf() as s:
            return event_id if s.get(MockCalendarEvent, event_id) is not None else None

    def list_events(self) -> list[dict]:
        with self._sf() as s:
            rows = s.scalars(select(MockCalendarEvent).order_by(MockCalendarEvent.start))
            return [{"event_id": e.event_id, "summary": e.summary,
                     "start": as_aware(e.start).isoformat(), "end": as_aware(e.end).isoformat(),
                     "link": e.link} for e in rows]  # fmt: skip


def seed_mock_inbox(session_factory: sessionmaker[Session], records: list[EmailRecord]) -> int:
    """Load synthetic emails into the mock mailbox. Returns how many were new."""
    added = 0
    with session_factory() as s, s.begin():
        for r in records:
            if s.get(MockMessage, r.id) is None:
                s.add(MockMessage(gmail_message_id=r.id, thread_id=f"t-{r.id}", sender=r.sender,
                                  to=r.to, subject=r.subject, body=r.body,
                                  received_at=r.received_at))  # fmt: skip
                added += 1
    return added
