"""M3: LLM wrapper against the real Anthropic SDK over a mock HTTP transport (offline)."""

from __future__ import annotations

import pytest

from agent.config import Settings
from agent.llm import (
    FALLBACK_BETA,
    AnthropicAdapter,
    FakeLLM,
    LLMCallError,
    LLMOutputError,
    LLMRefusalError,
    LLMRouter,
)
from agent.prompt_loader import load_prompt, render_email
from agent.schemas import Classification, Draft, EmailRecord, Label
from tests.conftest import message_response

GOOD = {"label": "interview", "confidence": 0.92, "suspected_scam": False, "rationale": "Invite."}


def _router(settings: Settings, client) -> LLMRouter:
    return LLMRouter(settings, adapters={"anthropic": AnthropicAdapter(settings.llm, client)})


def _classify_prompt(email: EmailRecord):
    return load_prompt("classify").render(email=render_email(email))


class TestRequestShape:
    def test_classify_request(self, settings, mock_anthropic, email) -> None:
        client, tx = mock_anthropic(message_response(GOOD))
        _router(settings, client).structured("classify", Classification, _classify_prompt(email))

        body = tx.last_body
        cfg = settings.nodes.classify
        assert body["model"] == cfg.model_id
        assert body["max_tokens"] == cfg.max_tokens
        assert body["output_config"]["effort"] == cfg.effort
        schema = body["output_config"]["format"]["schema"]
        assert set(schema["properties"]) == set(Classification.model_fields)
        # Things current models reject, or that we deliberately never send:
        for banned in ("temperature", "top_p", "top_k", "tool_choice", "tools", "fallbacks"):
            assert banned not in body
        assert tx.requests[-1].headers.get("anthropic-beta") is None

    def test_email_goes_in_user_turn_only(self, settings, mock_anthropic, email) -> None:
        client, tx = mock_anthropic(message_response(GOOD))
        _router(settings, client).structured("classify", Classification, _classify_prompt(email))
        body = tx.last_body
        assert email.body in body["messages"][0]["content"]
        assert email.body not in str(body["system"])
        assert [m["role"] for m in body["messages"]] == ["user"]

    def test_draft_uses_server_side_fallback(self, settings, mock_anthropic, email) -> None:
        assert settings.nodes.draft.refusal_fallback
        draft = {"subject": "Re: Interview", "body": "Confirmed.\n\nSam Tan"}
        client, tx = mock_anthropic(message_response(draft, model="claude-sonnet-5-5"))
        prompt = load_prompt("draft").render(
            email=render_email(email), candidate_name="Sam Tan", kind="confirm_interview",
            company="Acme Robotics", role="AI Engineer Intern", interview="x", deadline="unknown",
        )  # fmt: skip
        _router(settings, client).structured("draft", Draft, prompt)
        assert FALLBACK_BETA in tx.requests[-1].headers["anthropic-beta"]
        assert tx.last_body["fallbacks"] == "default"


class TestUsage:
    def test_usage_and_cost(self, settings, mock_anthropic, email) -> None:
        usage = {"input_tokens": 1000, "output_tokens": 200, "cache_read_input_tokens": 500,
                 "cache_creation_input_tokens": 0}  # fmt: skip
        client, _ = mock_anthropic(message_response(GOOD, usage=usage))
        parsed, u = _router(settings, client).structured(
            "classify", Classification, _classify_prompt(email)
        )
        assert parsed.label is Label.INTERVIEW
        p = settings.pricing_usd_per_mtok["anthropic:claude-haiku-5-5"]
        expected = (1000 * p.input + 200 * p.output + 500 * p.cache_read) / 1e6
        assert u.cost_usd == pytest.approx(expected)
        assert (u.input_tokens, u.output_tokens, u.cache_read_tokens) == (1000, 200, 500)
        assert u.node == "classify" and u.prompt_version == load_prompt("classify").version
        assert u.latency_ms >= 0 and not u.fell_back

    def test_usage_record_contains_no_content(self, settings, mock_anthropic, email) -> None:
        client, _ = mock_anthropic(message_response(GOOD))
        _, u = _router(settings, client).structured(
            "classify", Classification, _classify_prompt(email)
        )
        dumped = u.model_dump_json()
        for secret in (email.body, email.subject, email.sender, GOOD["rationale"]):
            assert secret not in dumped

    def test_unpriced_served_model_gives_none_cost(self, settings, mock_anthropic, email) -> None:
        client, _ = mock_anthropic(message_response(GOOD, model="claude-some-fallback"))
        _, u = _router(settings, client).structured(
            "classify", Classification, _classify_prompt(email)
        )
        assert u.model == "claude-some-fallback" and u.cost_usd is None


class TestFailures:
    def test_refusal(self, settings, mock_anthropic, email) -> None:
        body = message_response(None, stop_reason="refusal",
                                stop_details={"type": "refusal", "category": "cyber",
                                              "explanation": None})  # fmt: skip
        client, _ = mock_anthropic(body)
        with pytest.raises(LLMRefusalError, match="cyber") as exc:
            _router(settings, client).structured(
                "classify", Classification, _classify_prompt(email)
            )
        assert exc.value.usage is not None and exc.value.usage.cost_usd is not None

    def test_truncated(self, settings, mock_anthropic, email) -> None:
        client, _ = mock_anthropic(message_response(None, stop_reason="max_tokens"))
        with pytest.raises(LLMOutputError, match="truncated"):
            _router(settings, client).structured(
                "classify", Classification, _classify_prompt(email)
            )

    def test_constraint_violation_hides_values(self, settings, mock_anthropic, email) -> None:
        bad = GOOD | {"confidence": 1.7, "rationale": "SECRET-ish text"}
        client, _ = mock_anthropic(message_response(bad))
        with pytest.raises(LLMOutputError) as exc:
            _router(settings, client).structured(
                "classify", Classification, _classify_prompt(email)
            )
        assert "confidence" in str(exc.value)
        assert "1.7" not in str(exc.value) and "SECRET" not in str(exc.value)

    @pytest.mark.parametrize("status", [401, 429, 500])
    def test_api_errors_wrapped(self, settings, mock_anthropic, email, status) -> None:
        client, _ = mock_anthropic({"type": "error", "error": {"type": "x", "message": "m"}},
                                   status=status)  # fmt: skip
        with pytest.raises(LLMCallError):
            _router(settings, client).structured(
                "classify", Classification, _classify_prompt(email)
            )

    def test_unknown_provider(self, settings) -> None:
        router = LLMRouter(settings)
        with pytest.raises(ValueError, match="unknown LLM provider"):
            router._adapter("nope")


class TestFakeLLM:
    def test_returns_validated_and_records(self, email) -> None:
        fake = FakeLLM({"classify": lambda _p: GOOD})
        prompt = _classify_prompt(email)
        parsed, usage = fake.structured("classify", Classification, prompt)
        assert isinstance(parsed, Classification) and parsed.confidence == 0.92
        assert fake.calls == [prompt] and usage.cost_usd == 0.0

    def test_raises_given_exception(self, email) -> None:
        fake = FakeLLM({"classify": lambda _p: LLMRefusalError("no", "classify")})
        with pytest.raises(LLMRefusalError):
            fake.structured("classify", Classification, _classify_prompt(email))

    def test_invalid_output_fails_validation(self, email) -> None:
        fake = FakeLLM({"classify": lambda _p: GOOD | {"confidence": 3}})
        with pytest.raises(Exception, match="confidence"):
            fake.structured("classify", Classification, _classify_prompt(email))

    def test_missing_handler(self, email) -> None:
        with pytest.raises(KeyError):
            FakeLLM({}).structured("classify", Classification, _classify_prompt(email))
