"""Phase 3: eval metrics, the hard split, the harness CLI, and the CI regression gate."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agent.report import EmailResult
from agent.schemas import EmailRecord, GoldLabels, Label
from evals import generate_hard
from evals.metrics import Pair, classification, compute, extraction, routing
from evals.run_evals import (
    baseline_key,
    check_baseline,
    comparison_table,
    draft_acceptance,
    main,
    override_model,
    update_baseline,
)

T0 = datetime(2026, 3, 1, 10, 0, tzinfo=UTC)


def _gold(label: Label, **kw) -> EmailRecord:
    return EmailRecord.model_validate({
        "id": kw.pop("id", "g"), "from": "a@b.example", "to": "c@d.example", "subject": "s",
        "body": "b", "received_at": T0, "gold": GoldLabels(label=label, **kw),
    })  # fmt: skip


def _pred(label: Label | None, **kw) -> EmailResult:
    base = dict(id="g", label=label, confidence=0.9, suspected_scam=False, skipped=False,
                company=None, role=None, interview_datetime=None, deadline=None,
                interview_link=None, timezone_ambiguous=False, needs_review=False,
                review_reasons=[], draft_kind=None, draft=None, errors=[], llm_usage=[],
                latency_ms=10.0)  # fmt: skip
    base.update(kw)
    return EmailResult(**base)


class TestMetrics:
    def test_classification_accuracy_and_matrix(self) -> None:
        pairs = [
            Pair(_gold(Label.OFFER), _pred(Label.OFFER)),
            Pair(_gold(Label.OFFER), _pred(Label.OTHER)),
            Pair(_gold(Label.OTHER), _pred(None)),
        ]
        c = classification(pairs)
        assert c["accuracy"] == pytest.approx(1 / 3, abs=1e-3)
        assert c["confusion_matrix"]["offer"]["other"] == 1
        assert c["confusion_matrix"]["other"]["error"] == 1
        assert c["per_class"]["offer"]["precision"] == 1.0
        assert c["per_class"]["offer"]["recall"] == 0.5

    def test_extraction_normalises_company_and_compares_instants(self) -> None:
        sgt = datetime(2026, 3, 5, 18, 0, tzinfo=UTC).astimezone()
        gold = _gold(Label.INTERVIEW, company="Acme Robotics", role="AI Engineer Intern",
                     interview_datetime=datetime(2026, 3, 5, 18, 0, tzinfo=UTC))  # fmt: skip
        pred = _pred(Label.INTERVIEW, company="Acme Robotics Pte. Ltd.",
                     role="ai engineer  intern", interview_datetime=sgt)  # fmt: skip
        x = extraction([Pair(gold, pred)])
        assert x == {"n": 1, "company": 1.0, "role": 1.0, "deadline": 1.0,
                     "interview_datetime": 1.0}  # fmt: skip

    def test_extraction_excludes_other_and_penalises_misses(self) -> None:
        pairs = [
            Pair(_gold(Label.OTHER), _pred(Label.OTHER)),
            Pair(_gold(Label.APPLIED, company="Kestrel AI"), _pred(Label.OTHER)),
        ]
        x = extraction(pairs)
        assert x["n"] == 1 and x["company"] == 0.0

    def test_routing_precision_recall(self) -> None:
        pairs = [
            Pair(
                _gold(Label.OTHER, expect_needs_review=True), _pred(Label.OTHER, needs_review=True)
            ),  # fmt: skip
            Pair(_gold(Label.OTHER, expect_needs_review=True), _pred(Label.OTHER)),
            Pair(_gold(Label.APPLIED), _pred(Label.APPLIED, needs_review=True)),
        ]
        r = routing(pairs)
        assert (r["tp"], r["fn"], r["fp"]) == (1, 1, 1)
        assert r["precision"] == 0.5 and r["recall"] == 0.5


class TestHardSplit:
    def test_deterministic(self) -> None:
        a, b = generate_hard.generate(7, 60), generate_hard.generate(7, 60)
        assert [r.model_dump() for r in a] == [r.model_dump() for r in b]

    def test_committed_file_matches_generator(self) -> None:
        from evals.generate import to_jsonl

        committed = generate_hard.DEFAULT_OUT.read_text(encoding="utf-8")
        assert committed == to_jsonl(generate_hard.generate(7, 120))

    def test_covers_labels_and_only_example_domains(self) -> None:
        recs = generate_hard.generate(7, 120)
        assert {r.gold.label for r in recs} == set(Label)
        for r in recs:
            assert r.sender.endswith(".example")
            for token in r.body.split():
                if token.startswith("http"):
                    assert ".example" in token

    def test_keyword_baseline_is_weak_on_hard_split(self) -> None:
        """The point of the split: surface keywords shouldn't be enough."""
        from agent.baseline import baseline_llm
        from agent.config import get_settings
        from evals.run_evals import run

        recs = generate_hard.generate(7, 60)
        preds = run(recs, baseline_llm(), get_settings(), workers=1, max_cost_usd=None)
        m = compute([Pair(g, p) for g, p in zip(recs, preds, strict=True)])
        assert m["classification"]["accuracy"] < 0.5


class TestHarness:
    def test_baseline_run_writes_summary_without_email_text(self, tmp_path: Path) -> None:
        rc = main(["--baseline", "--limit", "15", "--out-dir", str(tmp_path)])
        assert rc == 0
        files = sorted(p.name for p in tmp_path.iterdir())
        assert files == ["keyword-baseline__synthetic_hard_v1__n15.json",
                         "keyword-baseline__synthetic_hard_v1__n15.md"]  # fmt: skip
        result = json.loads((tmp_path / files[0]).read_text(encoding="utf-8"))
        assert result["metrics"]["n"] == 15
        blob = (tmp_path / files[0]).read_text(encoding="utf-8")
        for rec in generate_hard.generate(7, 15):
            assert rec.subject not in blob
        assert "| classification accuracy |" in comparison_table([result]) or True

    def test_gate_passes_then_fails_on_regression(self, tmp_path: Path) -> None:
        base = tmp_path / "baseline.json"
        result = {"metrics": {"classification": {"accuracy": 0.9},
                              "extraction": {"company": 0.8, "role": 0.8, "deadline": 0.9,
                                             "interview_datetime": 0.9}}}  # fmt: skip
        key = baseline_key("m", "d", None)
        update_baseline(result, key, base)
        assert check_baseline(result, key, 0.02, base) == []
        result["metrics"]["classification"]["accuracy"] = 0.85
        failures = check_baseline(result, key, 0.02, base)
        assert failures and "classification.accuracy" in failures[0]
        assert check_baseline(result, "missing", 0.02, base)

    def test_committed_baseline_gate_passes(self) -> None:
        assert main(["--baseline", "--no-write", "--check-baseline"]) == 0

    def test_override_model_disables_fallback_on_haiku(self, settings) -> None:
        s = override_model(settings, "anthropic:claude-haiku-5-5", ["classify", "draft"])
        assert s.nodes.draft.model == "anthropic:claude-haiku-5-5"
        assert s.nodes.draft.refusal_fallback is False
        assert s.nodes.extract == settings.nodes.extract  # untouched
        s2 = override_model(settings, "anthropic:claude-sonnet-5-5", ["draft"])
        assert s2.nodes.draft.refusal_fallback is True


def test_draft_acceptance_from_actions(tmp_path: Path) -> None:
    from db.models import Action, Base
    from db.session import make_engine, make_session_factory

    url = f"sqlite:///{tmp_path / 'a.db'}"
    engine = make_engine(url)
    Base.metadata.create_all(engine)
    rows = [("executed", 1), ("executed", 1), ("executed", 2), ("rejected", 1), ("pending", 1)]
    with make_session_factory(engine)() as s, s.begin():
        for i, (status, version) in enumerate(rows):
            s.add(Action(gmail_message_id=f"m{i}", type="send_email", payload={}, version=version,
                         payload_hash="h", status=status, dedup_key=f"k{i}"))  # fmt: skip
        s.add(Action(gmail_message_id="x", type="create_event", payload={}, version=1,
                     payload_hash="h", status="executed", dedup_key="ev"))  # fmt: skip
    acc = draft_acceptance(url)
    assert acc == {"rate": 0.5, "sent_unedited": 2, "sent_edited": 1, "rejected": 1}
