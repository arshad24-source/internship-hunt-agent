"""normalize: deterministic date parsing and link validation. No LLM.

Dates arrive as verbatim text from the extract node. We parse them relative to when the email was
received, in day-first order. A missing timezone is detected by parsing twice under two different
default timezones: if the two results are different instants, the text never stated a timezone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlparse

import dateparser

from agent.config import Settings
from agent.schemas import Label, NormalizedFields, ReviewReason
from agent.state import PipelineState

_PROBE_TIMEZONES = ("UTC", "Asia/Tokyo")  # any two zones with different offsets work


# dateparser is eager: it turns strings like "n/a" into dates. A real date span has a digit or
# a relative day word.
_DATEISH_RE = re.compile(r"\d|\b(today|tomorrow|tonight)\b", re.IGNORECASE)
_TIME_RE = re.compile(r"\d{1,2}:\d{2}|\d\s*[ap]\.?m\b|\b(noon|midnight)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedDate:
    value: datetime
    explicit_tz: bool
    has_time: bool


def parse_datetime_text(text: str, received_at: datetime) -> ParsedDate | None:
    """Parse a date/time span, or return None if it isn't a usable date.

    Relative phrases ("tomorrow at 10am") resolve against `received_at` in its own timezone.
    If no timezone is written, the wall-clock time is interpreted in `received_at`'s timezone
    and `explicit_tz` is False.
    """
    if not _DATEISH_RE.search(text):
        return None
    base = received_at.replace(tzinfo=None)
    results = [
        dateparser.parse(
            text,
            settings={
                "DATE_ORDER": "DMY",
                "PREFER_DATES_FROM": "future",
                "RELATIVE_BASE": base,
                "RETURN_AS_TIMEZONE_AWARE": True,
                "TIMEZONE": tz,
            },
        )
        for tz in _PROBE_TIMEZONES
    ]
    first, second = results
    if first is None or second is None:
        return None
    has_time = bool(_TIME_RE.search(text))
    if first == second:  # aware datetimes compare as instants
        return ParsedDate(first.astimezone(received_at.tzinfo), True, has_time)
    # No timezone in the text: keep the wall-clock time, assume the email's own timezone.
    return ParsedDate(first.replace(tzinfo=received_at.tzinfo), False, has_time)


def validate_link(link: str, email_text: str) -> tuple[str | None, ReviewReason | None]:
    """Only http(s) URLs with a host, and only if the URL really appears in the email."""
    link = link.strip()
    parsed = urlparse(link)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None, ReviewReason.INVALID_LINK
    if link not in email_text:
        return None, ReviewReason.LINK_NOT_IN_EMAIL
    return link, None


def _parse_field(
    text: str | None,
    received_at: datetime,
    *,
    required: bool,
    needs_time: bool,
    missing_reason: ReviewReason,
    reasons: list[ReviewReason],
) -> tuple[datetime | None, bool]:
    """Parse one date field, appending review reasons. Returns (value, timezone_ambiguous)."""
    if not text or not text.strip():
        if required:
            reasons.append(missing_reason)
        return None, False
    parsed = parse_datetime_text(text, received_at)
    if parsed is None:
        reasons.append(ReviewReason.UNPARSEABLE_DATE)
        return None, False
    value = parsed.value
    if not parsed.has_time:
        if needs_time:
            # An interview with a date but no time can't go on a calendar.
            reasons.append(missing_reason)
            return None, False
        value = value.replace(hour=23, minute=59, second=0, microsecond=0)  # "by <date>"
    if value < received_at:
        reasons.append(ReviewReason.DATE_IN_PAST)
    # A date-only deadline has no timezone to state; only flag ambiguity when a time was given.
    return value, parsed.has_time and not parsed.explicit_tz


def normalize_node(state: PipelineState, settings: Settings) -> dict:
    email = state["email"]
    extraction = state["extraction"]
    classification = state["classification"]
    assert extraction is not None and classification is not None
    label = classification.label
    reasons: list[ReviewReason] = []

    interview, interview_ambiguous = _parse_field(
        extraction.interview_datetime_text,
        email.received_at,
        required=label is Label.INTERVIEW,
        needs_time=True,
        missing_reason=ReviewReason.MISSING_INTERVIEW_TIME,
        reasons=reasons,
    )
    deadline, deadline_ambiguous = _parse_field(
        extraction.deadline_text,
        email.received_at,
        required=label in (Label.ONLINE_ASSESSMENT, Label.OFFER),
        needs_time=False,
        missing_reason=ReviewReason.MISSING_DEADLINE,
        reasons=reasons,
    )
    ambiguous = interview_ambiguous or deadline_ambiguous
    if ambiguous:
        reasons.append(ReviewReason.TIMEZONE_AMBIGUOUS)

    link = None
    if extraction.interview_link:
        link, problem = validate_link(extraction.interview_link, f"{email.subject}\n{email.body}")
        if problem:
            reasons.append(problem)

    normalized = NormalizedFields(
        deadline=deadline,
        interview_datetime=interview,
        interview_link=link,
        timezone_ambiguous=ambiguous,
    )
    return {"normalized": normalized, "needs_review": bool(reasons), "review_reasons": reasons}


# Used by the draft node and the CLI report to show dates without another LLM call.
_WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December"]  # fmt: skip


def format_datetime(value: datetime | None, ambiguous: bool = False) -> str:
    if value is None:
        return "unknown"
    hour = value.hour % 12 or 12
    ampm = "AM" if value.hour < 12 else "PM"
    offset = value.strftime("%z")
    tz = "timezone not stated" if ambiguous else f"UTC{offset[:3]}:{offset[3:]}"
    return (
        f"{_WEEKDAYS[value.weekday()]}, {value.day} {_MONTHS[value.month - 1]} {value.year}, "
        f"{hour}:{value.minute:02d} {ampm} ({tz})"
    )


_URL_RE = re.compile(r"https?://[^\s<>()\"']+", re.IGNORECASE)
_EMAIL_ADDR_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def unverified_references(text: str, source: str) -> list[str]:
    """URLs and email addresses in `text` that don't appear in `source`.

    Used to catch drafts that would send the candidate's reply (or data) somewhere the original
    email never mentioned, e.g. because of a prompt injection.
    """
    found = _URL_RE.findall(text) + _EMAIL_ADDR_RE.findall(text)
    return [item.rstrip(".,;:") for item in found if item.rstrip(".,;:") not in source]
