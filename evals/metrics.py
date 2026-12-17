"""Pure metric functions for the eval harness. No I/O, no LLM; unit-tested directly."""

from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from agent.report import EmailResult
from agent.schemas import EmailRecord, Label
from db.tracker import normalize_key

ERROR = "error"  # pseudo-label when the pipeline produced no classification
EXTRACTION_FIELDS = ("company", "role", "deadline", "interview_datetime")


@dataclass(frozen=True)
class Pair:
    gold: EmailRecord
    pred: EmailResult


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def classification(pairs: list[Pair]) -> dict[str, Any]:
    labels = [lab.value for lab in Label]
    matrix = {g: {p: 0 for p in [*labels, ERROR]} for g in labels}
    correct = 0
    for pr in pairs:
        g = pr.gold.gold.label.value
        p = pr.pred.label.value if pr.pred.label else ERROR
        matrix[g][p] += 1
        correct += g == p
    per_class = {}
    for lab in labels:
        tp = matrix[lab][lab]
        fp = sum(matrix[g][lab] for g in labels if g != lab)
        fn = sum(v for p, v in matrix[lab].items() if p != lab)
        prec, rec = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
        f1 = round(2 * prec * rec / (prec + rec), 4) if prec and rec else 0.0
        per_class[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    return {
        "accuracy": _ratio(correct, len(pairs)),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def _norm_text(v: str | None, company: bool) -> str | None:
    if v is None or not v.strip():
        return None
    return normalize_key(v) if company else " ".join(v.casefold().split())


def _same(field: str, gold: Any, pred: Any) -> bool:
    if field in ("company", "role"):
        return _norm_text(gold, field == "company") == _norm_text(pred, field == "company")
    if gold is None or pred is None:
        return gold is None and pred is None
    assert isinstance(gold, datetime) and isinstance(pred, datetime)
    return gold == pred  # aware datetimes compare as instants


def extraction(pairs: list[Pair]) -> dict[str, Any]:
    """End-to-end field accuracy on emails whose gold label is a job label.

    A misclassified email counts as wrong for every field it lost; this is what the tracker sees.
    Both-empty counts as correct (e.g. no deadline in a rejection).
    """
    scope = [p for p in pairs if p.gold.gold.label is not Label.OTHER]
    out: dict[str, Any] = {"n": len(scope)}
    for f in EXTRACTION_FIELDS:
        ok = sum(_same(f, getattr(p.gold.gold, f), getattr(p.pred, f)) for p in scope)
        out[f] = _ratio(ok, len(scope))
    return out


def routing(pairs: list[Pair]) -> dict[str, Any]:
    """Did emails that need a human get flagged for review? Positive = expect_needs_review."""
    tp = fp = fn = tn = 0
    for p in pairs:
        want, got = p.gold.gold.expect_needs_review, p.pred.needs_review
        tp += want and got
        fp += (not want) and got
        fn += want and not got
        tn += not want and not got
    return {
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }  # fmt: skip


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return round(values[0], 1)
    return round(statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1], 1)


def cost_latency(pairs: list[Pair]) -> dict[str, Any]:
    costs = [p.pred.cost_usd for p in pairs]
    known = [c for c in costs if c is not None]
    lat = [p.pred.latency_ms for p in pairs]
    calls = sum(len(p.pred.llm_usage) for p in pairs)
    return {
        "cost_per_email_usd": round(sum(known) / len(known), 6) if known else None,
        "total_cost_usd": round(sum(known), 4) if known else None,
        "unpriced_emails": len(costs) - len(known),
        "latency_p50_ms": _pct(lat, 50),
        "latency_p95_ms": _pct(lat, 95),
        "llm_calls": calls,
        "input_tokens": sum(u.input_tokens for p in pairs for u in p.pred.llm_usage),
        "output_tokens": sum(u.output_tokens for p in pairs for u in p.pred.llm_usage),
    }


def errors(pairs: list[Pair]) -> dict[str, Any]:
    kinds = Counter(e.split(":")[0] for p in pairs for e in p.pred.errors)
    return {"emails_with_errors": sum(bool(p.pred.errors) for p in pairs), "kinds": dict(kinds)}


def by_edge_case(pairs: list[Pair]) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[Pair]] = {}
    for p in pairs:
        for e in p.gold.gold.edge_cases:
            buckets.setdefault(e.value, []).append(p)
    return {
        k: {"n": len(v), "label_accuracy": classification(v)["accuracy"]}
        for k, v in sorted(buckets.items())
    }


def compute(pairs: list[Pair]) -> dict[str, Any]:
    return {
        "n": len(pairs),
        "classification": classification(pairs),
        "extraction": extraction(pairs),
        "routing": routing(pairs),
        "cost_latency": cost_latency(pairs),
        "errors": errors(pairs),
        "edge_cases": by_edge_case(pairs),
    }
