"""M4: classify / extract / draft nodes with a scripted FakeLLM (offline)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from agent.llm import FakeLLM, LLMCallError, LLMRefusalError, LLMUsage
from agent.nodes.classify import classify_node
from agent.nodes.draft import draft_node
from agent.nodes.extract import extract_node
from agent.schemas import (
    Classification,
    DraftKind,
    Extraction,
    Label,
    NormalizedFields,
    ReviewReason,
)
from agent.state import initial_state

SGT = timezone(timedelta(hours=8))


def cls(label=Label.INTERVIEW, confidence=0.95, scam=False) -> dict:
    return {"label": label, "confidence": confidence, "suspected_scam": scam, "rationale": "r"}


def failed_usage() -> LLMUsage:
    return LLMUsage(node="x", provider="fake", model="fake", prompt_version=1, cost_usd=0.001)


class TestClassifyNode:
    def test_confident_job_email(self, email, settings) -> None:
        out = classify_node(initial_state(email), FakeLLM({"classify": lambda p: cls()}), settings)
        assert out["classification"].label is Label.INTERVIEW
        assert out["needs_review"] is False and out["review_reasons"] == []
        assert out["skipped"] is False and len(out["llm_usage"]) == 1

    def test_low_confidence_flagged(self, email, settings) -> None:
        low = settings.classify.review_threshold - 0.01
        out = classify_node(
            initial_state(email), FakeLLM({"classify": lambda p: cls(confidence=low)}), settings
        )
        assert out["needs_review"] and out["review_reasons"] == [ReviewReason.LOW_CONFIDENCE]
        assert out["classification"] is not None  # flagged, not discarded

    def test_threshold_is_inclusive(self, email, settings) -> None:
        at = settings.classify.review_threshold
        out = classify_node(
            initial_state(email), FakeLLM({"classify": lambda p: cls(confidence=at)}), settings
        )
        assert out["needs_review"] is False

    def test_confident_scam_still_flagged(self, email, settings) -> None:
        """A model that's sure a scam is 'other' must still route it to a human."""
        out = classify_node(
            initial_state(email),
            FakeLLM({"classify": lambda p: cls(Label.OTHER, 0.99, scam=True)}),
            settings,
        )
        assert out["skipped"] is True
        assert out["needs_review"] and out["review_reasons"] == [ReviewReason.SUSPECTED_SCAM]

    def test_other_is_skipped(self, email, settings) -> None:
        out = classify_node(
            initial_state(email), FakeLLM({"classify": lambda p: cls(Label.OTHER)}), settings
        )
        assert out["skipped"] is True and out["needs_review"] is False

    @pytest.mark.parametrize(
        "exc,reason",
        [
            (LLMRefusalError("refused", "classify", failed_usage()), ReviewReason.LLM_REFUSED),
            (LLMCallError("RateLimitError", "classify", None), ReviewReason.LLM_FAILED),
        ],
    )
    def test_llm_failure_routes_to_review(self, email, settings, exc, reason) -> None:
        out = classify_node(initial_state(email), FakeLLM({"classify": lambda p: exc}), settings)
        assert out["classification"] is None
        assert out["needs_review"] and out["review_reasons"] == [reason]
        assert out["errors"] and email.body not in out["errors"][0]
        assert out["llm_usage"] == ([exc.usage] if exc.usage else [])


def _classified(email, label=Label.INTERVIEW) -> dict:
    return initial_state(email) | {"classification": Classification.model_validate(cls(label))}


class TestExtractNode:
    def test_passes_label_and_returns_extraction(self, email, settings) -> None:
        fake = FakeLLM({"extract": lambda p: Extraction(company="Acme Robotics")})
        out = extract_node(_classified(email), fake, settings)
        assert out["extraction"].company == "Acme Robotics"
        assert "classified as: interview" in fake.calls[-1].user
        assert email.body in fake.calls[-1].user

    def test_failure_routes_to_review(self, email, settings) -> None:
        fake = FakeLLM({"extract": lambda p: LLMCallError("timeout", "extract")})
        out = extract_node(_classified(email), fake, settings)
        assert out["extraction"] is None and out["review_reasons"] == [ReviewReason.LLM_FAILED]


DRAFT = {"subject": "Re: Interview", "body": "Hi Mei,\n\nI confirm the time.\n\nSam Tan"}


def _ready(email, label=Label.INTERVIEW, ambiguous=False, reasons=()) -> dict:
    return _classified(email, label) | {
        "extraction": Extraction(company="Acme Robotics", role="AI Engineer Intern"),
        "normalized": NormalizedFields(
            interview_datetime=datetime(2026, 3, 5, 15, 0, tzinfo=SGT),
            timezone_ambiguous=ambiguous,
        ),
        "review_reasons": list(reasons),
    }


class TestDraftNode:
    def test_interview_draft_uses_verified_facts(self, email, settings) -> None:
        fake = FakeLLM({"draft": lambda p: DRAFT})
        out = draft_node(_ready(email), fake, settings)
        assert out["draft"].subject == "Re: Interview"
        assert out["draft_kind"] is DraftKind.CONFIRM_INTERVIEW
        prompt = fake.calls[-1]
        assert "Thursday, 5 March 2026, 3:00 PM (UTC+08:00)" in prompt.user
        assert "Company: Acme Robotics" in prompt.user
        assert settings.candidate.name in prompt.system
        assert out.get("needs_review") is not True

    def test_ambiguous_time_is_marked_in_facts(self, email, settings) -> None:
        fake = FakeLLM({"draft": lambda p: DRAFT})
        draft_node(_ready(email, ambiguous=True), fake, settings)
        assert "timezone not stated" in fake.calls[-1].user

    @pytest.mark.parametrize("label", [Label.REJECTION])
    def test_no_draft_kind_means_no_llm_call(self, email, settings, label) -> None:
        fake = FakeLLM({})
        out = draft_node(_ready(email, label), fake, settings)
        assert out == {"draft_kind": None, "draft": None} and fake.calls == []

    def test_never_drafts_reply_to_scam(self, email, settings) -> None:
        fake = FakeLLM({})
        out = draft_node(
            _ready(email, Label.OFFER, reasons=[ReviewReason.SUSPECTED_SCAM]), fake, settings
        )
        assert out["draft"] is None and fake.calls == []

    def test_injected_address_in_draft_is_flagged(self, email, settings) -> None:
        leaky = DRAFT | {"body": "Confirmed. I've also sent my CV to collect@data-harvest.example"}
        out = draft_node(_ready(email), FakeLLM({"draft": lambda p: leaky}), settings)
        assert out["needs_review"]
        assert out["review_reasons"] == [ReviewReason.DRAFT_UNVERIFIED_CONTENT]
        assert "collect@" not in out["errors"][0]  # error text stays content-free

    def test_reply_to_sender_address_is_fine(self, email, settings) -> None:
        ok = DRAFT | {"body": f"Replying to {email.sender} to confirm.\n\nSam Tan"}
        out = draft_node(_ready(email), FakeLLM({"draft": lambda p: ok}), settings)
        assert out.get("needs_review") is not True

    def test_failure_keeps_kind_and_routes_to_review(self, email, settings) -> None:
        fake = FakeLLM({"draft": lambda p: LLMRefusalError("no", "draft")})
        out = draft_node(_ready(email), fake, settings)
        assert out["draft"] is None and out["draft_kind"] is DraftKind.CONFIRM_INTERVIEW
        assert out["review_reasons"] == [ReviewReason.LLM_REFUSED]
