"""Append-only audit log writer. Rejects anything that looks like content in details."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from db.models import AuditLog

# Keys that must never appear in audit details (they would carry email or draft content).
_FORBIDDEN_KEYS = {"body", "subject", "text", "content", "email", "payload", "draft", "prompt"}


def audit(
    session: Session,
    actor: str,
    event: str,
    *,
    gmail_message_id: str | None = None,
    action_id: int | None = None,
    **details: Any,
) -> None:
    bad = _FORBIDDEN_KEYS & set(details)
    if bad:
        raise ValueError(f"audit details may not contain content keys: {sorted(bad)}")
    session.add(
        AuditLog(
            actor=actor,
            event=event,
            gmail_message_id=gmail_message_id,
            action_id=action_id,
            details=details,
        )
    )
