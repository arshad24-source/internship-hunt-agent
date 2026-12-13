"""M1: schema validation for emails, gold labels, and LLM outputs."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from agent.schemas import (
    Classification,
    EdgeCase,
    EmailRecord,
    Extraction,
    GoldLabels,
    Label,
)


def _email(**overrides: object) -> dict:
    base = {
        "id": "syn-0001",
        "from": "careers@acme.example",
        "to": "candidate@mail.example",
        "subject": "Your application",
        "body": "Thanks for applying.",
        "received_at": "2026-03-02T09:15:00+08:00",
    }
    return base | overrides


class TestEmailRecord:
    def test_parses_from_alias_and_aware_datetime(self) -> None:
        rec = EmailRecord.model_validate(_email())
        assert rec.sender == "careers@acme.example"
        assert rec.received_at.utcoffset() is not None

    def test_round_trips_with_from_alias(self) -> None:
        rec = EmailRecord.model_validate(_email())
        dumped = rec.model_dump(mode="json", by_alias=True)
        assert "from" in dumped and "sender" not in dumped
        assert EmailRecord.model_validate(dumped) == rec

    def test_rejects_naive_received_at(self) -> None:
        with pytest.raises(ValidationError):
            EmailRecord.model_validate(_email(received_at="2026-03-02T09:15:00"))

    def test_rejects_unknown_fields(self) -> None:
        with pytest.raises(ValidationError):
            EmailRecord.model_validate(_email(cc="someone@x.example"))

    def test_rejects_empty_id(self) -> None:
        with pytest.raises(ValidationError):
            EmailRecord.model_validate(_email(id=""))

    def test_gold_labels_nested(self) -> None:
        rec = EmailRecord.model_validate(
            _email(gold={"label": "interview", "edge_cases": ["forwarded", "timezone_ambiguous"]})
        )
        assert rec.gold is not None
        assert rec.gold.label is Label.INTERVIEW
        assert rec.gold.edge_cases == [EdgeCase.FORWARDED, EdgeCase.TIMEZONE_AMBIGUOUS]


class TestGoldLabels:
    def test_rejects_unknown_label(self) -> None:
        with pytest.raises(ValidationError):
            GoldLabels.model_validate({"label": "ghosted"})

    def test_rejects_unknown_edge_case(self) -> None:
        with pytest.raises(ValidationError):
            GoldLabels.model_validate({"label": "offer", "edge_cases": ["sarcasm"]})

    def test_rejects_naive_interview_datetime(self) -> None:
        with pytest.raises(ValidationError):
            GoldLabels.model_validate(
                {"label": "interview", "interview_datetime": "2026-03-05T15:00:00"}
            )


class TestClassification:
    def test_valid(self) -> None:
        c = Classification(
            label=Label.OFFER,
            confidence=0.93,
            suspected_scam=False,
            rationale="Offer letter attached.",
        )
        assert c.label == "offer"

    @pytest.mark.parametrize("bad", [-0.01, 1.01])
    def test_confidence_bounds(self, bad: float) -> None:
        with pytest.raises(ValidationError):
            Classification(label=Label.OFFER, confidence=bad, suspected_scam=False, rationale="x")

    def test_rejects_label_outside_set(self) -> None:
        with pytest.raises(ValidationError):
            Classification.model_validate({"label": "spam", "confidence": 0.5, "rationale": "x"})

    def test_rationale_length_capped(self) -> None:
        with pytest.raises(ValidationError):
            Classification(
                label=Label.OTHER, confidence=0.5, suspected_scam=False, rationale="x" * 301
            )

    def test_json_schema_restricts_label_enum(self) -> None:
        """The schema sent to the LLM must enumerate exactly our labels."""
        schema = Classification.model_json_schema()
        enum = schema["$defs"]["Label"]["enum"]
        assert set(enum) == {label.value for label in Label}


class TestExtraction:
    def test_all_fields_optional(self) -> None:
        assert Extraction().model_dump() == {
            "company": None,
            "role": None,
            "deadline_text": None,
            "interview_datetime_text": None,
            "interview_link": None,
        }

    def test_caps_field_length(self) -> None:
        with pytest.raises(ValidationError):
            Extraction(company="A" * 121)


def test_label_values_are_stable() -> None:
    """Label strings are stored in datasets and (later) the DB; renaming one is a migration."""
    assert [label.value for label in Label] == [
        "applied",
        "online_assessment",
        "interview",
        "rejection",
        "offer",
        "other",
    ]


def test_utc_sanity() -> None:
    # Guard: AwareDatetime accepts UTC objects directly, not just strings.
    g = GoldLabels(label=Label.INTERVIEW, interview_datetime=datetime(2026, 3, 5, 7, tzinfo=UTC))
    assert g.interview_datetime is not None
