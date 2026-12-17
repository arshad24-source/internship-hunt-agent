"""Proposed actions and human approvals, bound to the exact payload.

An action's `payload_hash` covers its type, version and payload. A human approves a specific hash.
The executor re-computes the hash from what is stored right now and refuses to run unless it equals
the approved hash and version. Any edit bumps the version and needs a fresh approval.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from db.audit import audit
from db.models import Action, Approval

ActionType = Literal["send_email", "create_event", "update_tracker", "review_email"]


class _Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SendEmailPayload(_Payload):
    to: str = Field(min_length=3, max_length=200)
    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=4000)
    in_reply_to: str | None = None  # gmail message id being replied to
    thread_id: str | None = None


class CreateEventPayload(_Payload):
    summary: str = Field(min_length=1, max_length=300)
    start: AwareDatetime
    end: AwareDatetime
    description: str | None = Field(default=None, max_length=2000)
    link: str | None = Field(default=None, max_length=500)


class UpdateTrackerPayload(_Payload):
    company: str = Field(min_length=1, max_length=120)
    role: str = Field(min_length=1, max_length=160)
    label: str
    deadline: AwareDatetime | None = None
    interview_at: AwareDatetime | None = None


class ReviewEmailPayload(_Payload):
    """A flagged email that produced no other action. Approving records a human check; it has
    no external side effect."""

    label: str | None = None
    confidence: float | None = None
    reasons: list[str] = Field(default_factory=list)


PAYLOAD_MODELS: dict[str, type[_Payload]] = {
    "send_email": SendEmailPayload,
    "create_event": CreateEventPayload,
    "update_tracker": UpdateTrackerPayload,
    "review_email": ReviewEmailPayload,
}


class ApprovalError(Exception):
    """An approval rule was violated. Messages carry ids and statuses only."""


def canonical_payload(action_type: str, payload: dict[str, Any] | _Payload) -> dict[str, Any]:
    """Validate and normalise a payload to plain JSON types."""
    model = PAYLOAD_MODELS[action_type]
    obj = payload if isinstance(payload, model) else model.model_validate(payload)
    return obj.model_dump(mode="json")


def compute_hash(action_type: str, version: int, payload: dict[str, Any]) -> str:
    blob = json.dumps(
        {"type": action_type, "version": version, "payload": payload},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def propose(
    session: Session,
    *,
    action_type: ActionType,
    payload: dict[str, Any] | _Payload,
    gmail_message_id: str,
    dedup_key: str,
    application_id: int | None = None,
    needs_review: bool = False,
    review_note: str | None = None,
    actor: str = "agent",
) -> Action | None:
    """Create a pending action, or return None if an identical proposal already exists."""
    if session.scalar(select(Action.id).where(Action.dedup_key == dedup_key)) is not None:
        audit(
            session,
            actor,
            "action_deduplicated",
            gmail_message_id=gmail_message_id,
            action_type=action_type,
        )
        return None
    data = canonical_payload(action_type, payload)
    action = Action(
        gmail_message_id=gmail_message_id,
        application_id=application_id,
        type=action_type,
        payload=data,
        version=1,
        payload_hash=compute_hash(action_type, 1, data),
        status="pending",
        dedup_key=dedup_key,
        needs_review=needs_review,
        review_note=review_note,
    )
    session.add(action)
    session.flush()
    audit(
        session,
        actor,
        "action_proposed",
        gmail_message_id=gmail_message_id,
        action_id=action.id,
        action_type=action_type,
        version=1,
        payload_hash=action.payload_hash,
        needs_review=needs_review,
    )
    return action


def _get(session: Session, action_id: int) -> Action:
    action = session.get(Action, action_id, with_for_update=True)
    if action is None:
        raise ApprovalError(f"action {action_id} not found")
    return action


def decide(
    session: Session,
    action_id: int,
    *,
    decision: Literal["approved", "rejected"],
    decided_by: str,
    expected_hash: str,
) -> Approval:
    """Record a human decision on the version the human actually saw (`expected_hash`)."""
    action = _get(session, action_id)
    if action.status != "pending":
        raise ApprovalError(f"action {action_id} is {action.status}, not pending")
    if expected_hash != action.payload_hash:
        raise ApprovalError(f"action {action_id} changed since it was shown; review it again")
    approval = Approval(
        action_id=action.id,
        version=action.version,
        payload_hash=action.payload_hash,
        decision=decision,
        decided_by=decided_by,
    )
    session.add(approval)
    action.status = decision
    session.flush()
    audit(
        session,
        f"human:{decided_by}",
        f"action_{decision}",
        gmail_message_id=action.gmail_message_id,
        action_id=action.id,
        version=action.version,
        payload_hash=action.payload_hash,
    )
    return approval


def edit(
    session: Session, action_id: int, new_payload: dict[str, Any], *, edited_by: str
) -> Action:
    """Change a not-yet-executed action. Bumps the version; earlier approvals stop applying."""
    action = _get(session, action_id)
    if action.status not in ("pending", "approved"):
        raise ApprovalError(f"action {action_id} is {action.status}; it can't be edited")
    data = canonical_payload(action.type, new_payload)
    action.version += 1
    action.payload = data
    action.payload_hash = compute_hash(action.type, action.version, data)
    action.status = "pending"
    session.flush()
    audit(
        session,
        f"human:{edited_by}",
        "action_edited",
        gmail_message_id=action.gmail_message_id,
        action_id=action.id,
        version=action.version,
        payload_hash=action.payload_hash,
    )
    return action


# States an approved action can be in while being (re)tried. A retry still needs the approval.
RETRYABLE_STATUSES = ("approved", "executing", "failed", "unknown")


def verify_for_execution(session: Session, action: Action) -> Approval:
    """Raise unless the action's current content carries a valid, matching approval."""
    if action.status not in RETRYABLE_STATUSES:
        raise ApprovalError(f"action {action.id} is {action.status}, not approved")
    current_hash = compute_hash(action.type, action.version, action.payload)
    if current_hash != action.payload_hash:
        raise ApprovalError(f"action {action.id} payload was modified after hashing")
    latest = session.scalar(
        select(Approval).where(Approval.action_id == action.id).order_by(Approval.id.desc())
    )
    if latest is None or latest.decision != "approved":
        raise ApprovalError(f"action {action.id} has no approval")
    if latest.version != action.version or latest.payload_hash != current_hash:
        raise ApprovalError(f"action {action.id} changed after approval; fresh approval needed")
    return latest


def pending_actions(session: Session, gmail_message_id: str | None = None) -> list[Action]:
    q = select(Action).where(Action.status == "pending").order_by(Action.id)
    if gmail_message_id is not None:
        q = q.where(Action.gmail_message_id == gmail_message_id)
    return list(session.scalars(q))


def summarize_action(action: Action) -> dict[str, Any]:
    """What a reviewer sees. Includes the payload (needed to decide), so don't log this."""
    return {
        "action_id": action.id,
        "type": action.type,
        "version": action.version,
        "payload_hash": action.payload_hash,
        "needs_review": action.needs_review,
        "review_note": action.review_note,
        "payload": action.payload,
    }


def iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None
