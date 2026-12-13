"""M5: graph wiring, routing, end-to-end runs with the offline baseline, and the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agent.llm
from agent.__main__ import load_emails, main
from agent.baseline import baseline_llm
from agent.graph import NODE_NAMES, build_graph
from agent.llm import FakeLLM, LLMCallError
from agent.schemas import Label, ReviewReason
from agent.state import initial_state
from evals.generate import generate, write_jsonl


def cls(label=Label.INTERVIEW, confidence=0.95, scam=False) -> dict:
    return {"label": label, "confidence": confidence, "suspected_scam": scam, "rationale": "r"}


EXTRACT = {"company": "Acme Robotics", "role": "AI Engineer Intern",
           "interview_datetime_text": "5 March 2026 at 3:00 PM SGT"}  # fmt: skip
DRAFT = {"subject": "Re: Interview", "body": "Confirmed.\n\nSam Tan"}


def _run(email, settings, **handlers):
    fake = FakeLLM(handlers)
    state = build_graph(fake, settings).invoke(initial_state(email))
    return state, [c.node for c in fake.calls]


class TestWiring:
    def test_only_the_phase1_nodes_exist(self, settings) -> None:
        """No node in Phase 1 can send email or write a calendar."""
        nodes = set(build_graph(FakeLLM({}), settings).get_graph().nodes) - {"__start__", "__end__"}
        assert nodes == set(NODE_NAMES)


class TestRouting:
    def test_full_path_for_interview(self, email, settings) -> None:
        state, calls = _run(email, settings, classify=lambda p: cls(),
                            extract=lambda p: EXTRACT, draft=lambda p: DRAFT)  # fmt: skip
        assert calls == ["classify", "extract", "draft"]
        assert state["normalized"].interview_datetime is not None
        assert state["draft"].subject == "Re: Interview"
        assert state["needs_review"] is False
        assert len(state["llm_usage"]) == 3

    def test_other_stops_after_classify(self, email, settings) -> None:
        state, calls = _run(email, settings, classify=lambda p: cls(Label.OTHER))
        assert calls == ["classify"] and state["skipped"] is True

    def test_scam_stops_even_if_labelled_offer(self, email, settings) -> None:
        state, calls = _run(email, settings, classify=lambda p: cls(Label.OFFER, scam=True))
        assert calls == ["classify"]
        assert state["needs_review"] and ReviewReason.SUSPECTED_SCAM in state["review_reasons"]
        assert state.get("draft") is None

    def test_classify_failure_stops(self, email, settings) -> None:
        state, calls = _run(email, settings, classify=lambda p: LLMCallError("x", "classify"))
        assert calls == ["classify"] and state["needs_review"]

    def test_extract_failure_stops_before_draft(self, email, settings) -> None:
        state, calls = _run(email, settings, classify=lambda p: cls(),
                            extract=lambda p: LLMCallError("x", "extract"))  # fmt: skip
        assert calls == ["classify", "extract"]
        assert state["review_reasons"] == [ReviewReason.LLM_FAILED]

    def test_rejection_extracts_but_never_drafts(self, email, settings) -> None:
        state, calls = _run(email, settings, classify=lambda p: cls(Label.REJECTION),
                            extract=lambda p: {"company": "Acme Robotics"})  # fmt: skip
        assert calls == ["classify", "extract"]
        assert state["extraction"].company == "Acme Robotics" and state["draft"] is None

    def test_review_flags_accumulate_across_nodes(self, email, settings) -> None:
        no_tz = EXTRACT | {"interview_datetime_text": "6 Mar 2026, 15:30"}
        state, _ = _run(email, settings, classify=lambda p: cls(confidence=0.5),
                        extract=lambda p: no_tz, draft=lambda p: DRAFT)  # fmt: skip
        assert state["needs_review"] is True
        assert state["review_reasons"] == [
            ReviewReason.LOW_CONFIDENCE,
            ReviewReason.TIMEZONE_AMBIGUOUS,
        ]


@pytest.fixture(scope="module")
def runs():
    from agent.config import get_settings

    records = generate(seed=5, n=60)
    graph = build_graph(baseline_llm(), get_settings())
    return [(r, graph.invoke(initial_state(r))) for r in records]


class TestEndToEndBaseline:
    """The keyword baseline is tuned to the templates, so on synthetic data it should reproduce
    gold exactly. A failure here means the generator, parser, or routing changed behaviour."""

    def test_labels_and_review_match_gold(self, runs) -> None:
        for rec, state in runs:
            assert state["classification"].label is rec.gold.label, rec.id
            assert state["needs_review"] == rec.gold.expect_needs_review, rec.id

    def test_fields_match_gold(self, runs) -> None:
        for rec, state in runs:
            g = rec.gold
            if g.label is Label.OTHER:
                continue
            x, n = state["extraction"], state["normalized"]
            assert (x.company, x.role) == (g.company, g.role), rec.id
            assert n.interview_datetime == g.interview_datetime, rec.id
            assert n.deadline == g.deadline, rec.id
            assert n.interview_link == g.interview_link, rec.id

    def test_drafts_only_where_expected(self, runs) -> None:
        for rec, state in runs:
            should = rec.gold.label not in (Label.OTHER, Label.REJECTION)
            assert (state.get("draft") is not None) == should, rec.id


class TestCLI:
    @pytest.fixture
    def dataset(self, tmp_path: Path) -> Path:
        path = tmp_path / "emails.jsonl"
        write_jsonl(generate(seed=9, n=20), path)
        return path

    def test_load_emails_filters(self, dataset: Path) -> None:
        assert len(load_emails(dataset, limit=5)) == 5
        assert [r.id for r in load_emails(dataset, offset=18)] == ["syn-0019", "syn-0020"]
        assert [r.id for r in load_emails(dataset, ids=["syn-0003", "nope"])] == ["syn-0003"]

    def test_run_writes_results_without_email_content(
        self, dataset: Path, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        # Fake mode must never build a real API client.
        monkeypatch.setattr(agent.llm.anthropic, "Anthropic",
                            lambda *a, **k: pytest.fail("real client created"))  # fmt: skip
        out_dir = tmp_path / "runs"
        code = main(["run", "--input", str(dataset), "--limit", "8", "--fake-llm",
                     "--out-dir", str(out_dir)])  # fmt: skip
        assert code == 0

        [results_file] = out_dir.glob("*_fake.jsonl")
        lines = results_file.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 8
        summary = json.loads(results_file.with_suffix(".summary.json").read_text())
        assert summary["emails"] == 8 and summary["label_accuracy_vs_gold"] == 1.0

        # Privacy: the run file holds conclusions, not a copy of the emails.
        raw = results_file.read_text(encoding="utf-8")
        for email in load_emails(dataset, limit=8):
            first_body_line = next(ln for ln in email.body.splitlines() if len(ln) > 25)
            assert first_body_line not in raw

        printed = capsys.readouterr().out
        assert "syn-0001" in printed and "label accuracy vs gold" in printed

    def test_empty_selection_fails(self, dataset: Path, tmp_path: Path) -> None:
        code = main(["run", "--input", str(dataset), "--ids", "nope", "--fake-llm",
                     "--out-dir", str(tmp_path)])  # fmt: skip
        assert code == 1
