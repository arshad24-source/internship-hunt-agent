"""Pydantic models for emails, gold labels, and every structured LLM output.

Field descriptions on LLM-output models are sent to the model as part of the JSON schema,
so they double as extraction instructions. Keep them precise.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class Label(StrEnum):
    APPLIED = "applied"
    ONLINE_ASSESSMENT = "online_assessment"
    INTERVIEW = "interview"
    REJECTION = "rejection"
    OFFER = "offer"
    OTHER = "other"


class EdgeCase(StrEnum):
    FORWARDED = "forwarded"
    MULTIPLE_DATES = "multiple_dates"
    TIMEZONE_AMBIGUOUS = "timezone_ambiguous"
    RECRUITER_CHITCHAT = "recruiter_chitchat"
    PORTAL_NOTIFICATION = "portal_notification"
    NON_ENGLISH = "non_english"
    LOOKALIKE_SPAM = "lookalike_spam"
    PROMPT_INJECTION = "prompt_injection"


class ReviewReason(StrEnum):
    """Why an email needs a human. Set by deterministic code, never by the LLM directly."""

    LOW_CONFIDENCE = "low_confidence"
    SUSPECTED_SCAM = "suspected_scam"
    LLM_REFUSED = "llm_refused"
    LLM_FAILED = "llm_failed"
    TIMEZONE_AMBIGUOUS = "timezone_ambiguous"
    UNPARSEABLE_DATE = "unparseable_date"
    MISSING_INTERVIEW_TIME = "missing_interview_time"
    MISSING_DEADLINE = "missing_deadline"
    DATE_IN_PAST = "date_in_past"
    INVALID_LINK = "invalid_link"
    LINK_NOT_IN_EMAIL = "link_not_in_email"
    DRAFT_UNVERIFIED_CONTENT = "draft_unverified_content"
    AGENT_REQUESTED_CLARIFICATION = "agent_requested_clarification"
    MISSING_COMPANY_OR_ROLE = "missing_company_or_role"
    TRACKER_TRANSITION_BLOCKED = "tracker_transition_blocked"
    TRACKER_REOPENED = "tracker_reopened"


class ToolChoice(StrEnum):
    """Tools the plan step can choose. Side-effecting ones only ever produce *proposals*."""

    UPDATE_TRACKER = "update_tracker"
    DRAFT_REPLY = "draft_reply"
    PROPOSE_EVENT = "propose_event"
    REQUEST_CLARIFICATION = "request_clarification"


class DraftKind(StrEnum):
    FOLLOW_UP = "follow_up"
    ACKNOWLEDGE = "acknowledge"
    CONFIRM_INTERVIEW = "confirm_interview"
    THANK_YOU = "thank_you"


# --- Input data -------------------------------------------------------------------------------


class GoldLabels(BaseModel):
    """Ground truth for a synthetic email. Known by construction, never produced by an LLM."""

    model_config = ConfigDict(extra="forbid")

    label: Label
    company: str | None = None
    role: str | None = None
    deadline: AwareDatetime | None = None
    interview_datetime: AwareDatetime | None = None
    interview_link: str | None = None
    expect_needs_review: bool = False
    edge_cases: list[EdgeCase] = Field(default_factory=list)


class EmailRecord(BaseModel):
    """One email as the pipeline sees it. `gold` is only present in labelled datasets."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: str = Field(min_length=1)
    sender: str = Field(alias="from", min_length=1)
    to: str = Field(min_length=1)
    subject: str
    body: str
    received_at: AwareDatetime
    gold: GoldLabels | None = None


# --- LLM outputs ------------------------------------------------------------------------------


class Classification(BaseModel):
    """Output of the classify node."""

    label: Label = Field(description="The single best category for this email.")
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Your confidence in the label, from 0.0 to 1.0. Use lower values when the "
        "email is ambiguous, looks like spam or phishing, or mixes several categories.",
    )
    suspected_scam: bool = Field(
        description="True if the email shows scam or phishing signs: payment or gift-card "
        "requests, requests for ID or bank details, a sender domain that doesn't match the "
        "company it claims to be, or an offer with no application or interview process."
    )
    rationale: str = Field(
        max_length=300,
        description="One short sentence explaining the label. No quotes from the email.",
    )


class Extraction(BaseModel):
    """Output of the extract node. Dates are copied verbatim; code parses them later."""

    company: str | None = Field(
        default=None, max_length=120, description="Hiring company name, or null if not stated."
    )
    role: str | None = Field(
        default=None, max_length=160, description="Job/internship title, or null if not stated."
    )
    deadline_text: str | None = Field(
        default=None,
        max_length=120,
        description="The deadline (e.g. for an assessment or offer response) copied exactly as "
        "written in the email, including any time and timezone. Null if none.",
    )
    interview_datetime_text: str | None = Field(
        default=None,
        max_length=120,
        description="The interview date and time copied exactly as written, including any "
        "timezone. Null if none.",
    )
    interview_link: str | None = Field(
        default=None, max_length=500, description="Video-call or scheduling link for the interview."
    )


class NormalizedFields(BaseModel):
    """Output of the deterministic normalize node."""

    deadline: AwareDatetime | None = None
    interview_datetime: AwareDatetime | None = None
    interview_link: str | None = None
    # True if a date was written without a timezone; the value then assumes the email's own
    # timezone and the email is sent for review.
    timezone_ambiguous: bool = False


class Draft(BaseModel):
    """Output of the draft node. A proposal only; nothing in Phase 1 can send it."""

    subject: str = Field(max_length=200, description="Reply subject line.")
    body: str = Field(
        max_length=4000, description="Plain-text reply body, signed as the candidate."
    )


class Plan(BaseModel):
    """Output of the plan node."""

    tools: list[ToolChoice] = Field(
        max_length=4,
        description="The tools to use for this email, each at most once. Choose only what the "
        "email actually calls for.",
    )
    reason: str = Field(max_length=300, description="One short sentence. No quotes from the email.")
