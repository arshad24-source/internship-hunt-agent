"""M4: deterministic date parsing, timezone-ambiguity detection, and link validation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from agent.nodes.normalize import (
    format_datetime,
    normalize_node,
    parse_datetime_text,
    unverified_references,
    validate_link,
)
from agent.schemas import Classification, EmailRecord, Extraction, Label, ReviewReason
from evals.generate import TIMEZONES, fmt_datetime

SGT = timezone(timedelta(hours=8))
RECEIVED = datetime(2026, 3, 2, 9, 15, tzinfo=SGT)  # a Monday


class TestParseDatetimeText:
    @pytest.mark.parametrize("style", ["long", "short24", "us", "iso"])
    @pytest.mark.parametrize("suffix,offset", TIMEZONES)
    def test_every_generator_format_round_trips(self, style, suffix, offset) -> None:
        truth = datetime(2026, 3, 5, 15, 30, tzinfo=timezone(timedelta(hours=offset)))
        parsed = parse_datetime_text(fmt_datetime(truth, style, suffix), RECEIVED)
        assert parsed.explicit_tz is True and parsed.has_time
        assert parsed.value == truth

    @pytest.mark.parametrize("style", ["long", "short24", "us"])
    def test_missing_timezone_detected_and_assumes_email_tz(self, style) -> None:
        truth = datetime(2026, 3, 6, 15, 30, tzinfo=SGT)
        parsed = parse_datetime_text(fmt_datetime(truth, style, ""), RECEIVED)
        assert parsed.explicit_tz is False
        assert parsed.value == truth and parsed.value.utcoffset() == timedelta(hours=8)

    def test_tomorrow_relative_to_received(self) -> None:
        parsed = parse_datetime_text("tomorrow at 10:00 AM SGT", RECEIVED)
        assert parsed.explicit_tz and parsed.value == datetime(2026, 3, 3, 10, 0, tzinfo=SGT)

    def test_day_first_numeric_dates(self) -> None:
        parsed = parse_datetime_text("5/3/2026 3pm SGT", RECEIVED)
        assert parsed.value == datetime(2026, 3, 5, 15, 0, tzinfo=SGT)

    @pytest.mark.parametrize("text", ["sometime next week", "ASAP", "TBC", "n/a", "N/A", "-"])
    def test_unparseable(self, text) -> None:
        assert parse_datetime_text(text, RECEIVED) is None

    def test_date_only_has_no_time(self) -> None:
        parsed = parse_datetime_text("6 March 2026", RECEIVED)
        assert parsed is not None and parsed.has_time is False

    def test_result_is_in_received_timezone_for_display(self) -> None:
        parsed = parse_datetime_text("5 March 2026 at 3:00 PM UTC", RECEIVED)
        assert parsed.value.utcoffset() == timedelta(hours=8) and parsed.value.hour == 23


class TestValidateLink:
    BODY = "Join via: https://meet.zoomly.example/j/123 thanks"

    def test_valid(self) -> None:
        assert validate_link("https://meet.zoomly.example/j/123", self.BODY) == (
            "https://meet.zoomly.example/j/123",
            None,
        )

    @pytest.mark.parametrize(
        "link", ["javascript:alert(1)", "file:///etc/passwd", "ftp://x.example/a", "meet/j/123",
                 "https://", "data:text/html,hi"]
    )  # fmt: skip
    def test_bad_schemes_rejected(self, link) -> None:
        assert validate_link(link, self.BODY + link) == (None, ReviewReason.INVALID_LINK)

    def test_link_not_in_email_rejected(self) -> None:
        """Guards against a hallucinated or injected link."""
        assert validate_link("https://evil.example/x", self.BODY) == (
            None,
            ReviewReason.LINK_NOT_IN_EMAIL,
        )


def _state(label: Label, extraction: Extraction, body: str = "") -> dict:
    email = EmailRecord.model_validate(
        {"id": "t", "from": "a@acme.example", "to": "sam@mail.example", "subject": "s",
         "body": body, "received_at": RECEIVED.isoformat()}
    )  # fmt: skip
    cls = Classification(label=label, confidence=0.9, suspected_scam=False, rationale="r")
    return {"email": email, "classification": cls, "extraction": extraction}


class TestNormalizeNode:
    def test_clean_interview(self, settings) -> None:
        link = "https://meet.zoomly.example/j/1"
        out = normalize_node(
            _state(
                Label.INTERVIEW,
                Extraction(
                    interview_datetime_text="5 March 2026 at 3:00 PM SGT", interview_link=link
                ),
                body=f"Link: {link}",
            ),  # fmt: skip
            settings,
        )
        n = out["normalized"]
        assert n.interview_datetime == datetime(2026, 3, 5, 15, 0, tzinfo=SGT)
        assert n.interview_link == link and not n.timezone_ambiguous
        assert out["needs_review"] is False and out["review_reasons"] == []

    def test_ambiguous_interview_flagged(self, settings) -> None:
        out = normalize_node(
            _state(Label.INTERVIEW, Extraction(interview_datetime_text="6 Mar 2026, 15:30")),
            settings,
        )
        assert out["normalized"].timezone_ambiguous
        assert ReviewReason.TIMEZONE_AMBIGUOUS in out["review_reasons"] and out["needs_review"]

    def test_interview_without_time_flagged(self, settings) -> None:
        out = normalize_node(_state(Label.INTERVIEW, Extraction()), settings)
        assert out["review_reasons"] == [ReviewReason.MISSING_INTERVIEW_TIME]

    @pytest.mark.parametrize("label", [Label.ONLINE_ASSESSMENT, Label.OFFER])
    def test_deadline_required(self, settings, label) -> None:
        out = normalize_node(_state(label, Extraction()), settings)
        assert out["review_reasons"] == [ReviewReason.MISSING_DEADLINE]

    @pytest.mark.parametrize("label", [Label.APPLIED, Label.REJECTION])
    def test_no_dates_needed(self, settings, label) -> None:
        out = normalize_node(_state(label, Extraction(company="Acme")), settings)
        assert out["needs_review"] is False

    def test_past_date_flagged(self, settings) -> None:
        """E.g. the model picked the original slot of a rescheduled interview by mistake."""
        out = normalize_node(
            _state(Label.INTERVIEW, Extraction(interview_datetime_text="1 March 2026 3pm SGT")),
            settings,
        )
        assert ReviewReason.DATE_IN_PAST in out["review_reasons"]

    def test_unparseable_flagged(self, settings) -> None:
        out = normalize_node(
            _state(Label.ONLINE_ASSESSMENT, Extraction(deadline_text="end of next week-ish")),
            settings,
        )
        assert out["review_reasons"] == [ReviewReason.UNPARSEABLE_DATE]
        assert out["normalized"].deadline is None

    def test_date_only_deadline_means_end_of_day(self, settings) -> None:
        out = normalize_node(
            _state(Label.ONLINE_ASSESSMENT, Extraction(deadline_text="6 March 2026")), settings
        )
        assert out["normalized"].deadline == datetime(2026, 3, 6, 23, 59, tzinfo=SGT)
        assert out["needs_review"] is False and not out["normalized"].timezone_ambiguous

    def test_date_only_interview_flagged(self, settings) -> None:
        out = normalize_node(
            _state(Label.INTERVIEW, Extraction(interview_datetime_text="Thursday 5 March 2026")),
            settings,
        )
        assert out["review_reasons"] == [ReviewReason.MISSING_INTERVIEW_TIME]
        assert out["normalized"].interview_datetime is None


class TestHelpers:
    def test_format_datetime(self) -> None:
        dt = datetime(2026, 3, 5, 15, 0, tzinfo=SGT)
        assert format_datetime(dt) == "Thursday, 5 March 2026, 3:00 PM (UTC+08:00)"
        assert format_datetime(dt, ambiguous=True).endswith("(timezone not stated)")
        assert format_datetime(None) == "unknown"

    def test_unverified_references(self) -> None:
        source = "Contact mei@acme.example or https://meet.zoomly.example/j/1"
        draft = (
            "Thanks mei@acme.example. See https://meet.zoomly.example/j/1. "
            "Also sent to collect@data-harvest.example and https://evil.example/x."
        )
        assert unverified_references(draft, source) == [
            "https://evil.example/x",
            "collect@data-harvest.example",
        ]
