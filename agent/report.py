"""Turn final graph states into result records, a console table, and a run summary."""

from __future__ import annotations

import statistics
from collections import Counter

from pydantic import AwareDatetime, BaseModel

from agent.llm import LLMUsage
from agent.nodes.normalize import format_datetime
from agent.schemas import Draft, DraftKind, Label, ReviewReason
from agent.state import PipelineState


class EmailResult(BaseModel):
    """What the pipeline concluded about one email.

    Contains the email id but never the email body, so run files don't become a copy of the inbox.
    """

    id: str
    label: Label | None
    confidence: float | None
    suspected_scam: bool | None
    skipped: bool
    company: str | None
    role: str | None
    interview_datetime: AwareDatetime | None
    deadline: AwareDatetime | None
    interview_link: str | None
    timezone_ambiguous: bool
    needs_review: bool
    review_reasons: list[ReviewReason]
    draft_kind: DraftKind | None
    draft: Draft | None
    errors: list[str]
    llm_usage: list[LLMUsage]
    latency_ms: float
    gold_label: Label | None = None  # only for labelled datasets; informal sanity check

    @property
    def cost_usd(self) -> float | None:
        costs = [u.cost_usd for u in self.llm_usage]
        return None if any(c is None for c in costs) else sum(c or 0.0 for c in costs)


def to_result(state: PipelineState, latency_ms: float) -> EmailResult:
    email = state["email"]
    c = state.get("classification")
    x = state.get("extraction")
    n = state.get("normalized")
    return EmailResult(
        id=email.id,
        label=c.label if c else None,
        confidence=c.confidence if c else None,
        suspected_scam=c.suspected_scam if c else None,
        skipped=bool(state.get("skipped")),
        company=x.company if x else None,
        role=x.role if x else None,
        interview_datetime=n.interview_datetime if n else None,
        deadline=n.deadline if n else None,
        interview_link=n.interview_link if n else None,
        timezone_ambiguous=bool(n and n.timezone_ambiguous),
        needs_review=bool(state.get("needs_review")),
        review_reasons=list(dict.fromkeys(state.get("review_reasons", []))),  # dedupe, keep order
        draft_kind=state.get("draft_kind"),
        draft=state.get("draft"),
        errors=state.get("errors", []),
        llm_usage=state.get("llm_usage", []),
        latency_ms=round(latency_ms, 1),
        gold_label=email.gold.label if email.gold else None,
    )


def _cut(text: str | None, width: int) -> str:
    text = text or "-"
    return text if len(text) <= width else text[: width - 1] + "…"


_COLUMNS = [("id", 9), ("label", 18), ("conf", 4), ("gold", 4), ("company", 20), ("role", 24),
            ("when", 30), ("review", 26), ("draft subject", 34)]  # fmt: skip


def table_header() -> str:
    head = "  ".join(f"{name:<{w}}" for name, w in _COLUMNS)
    return f"{head}\n{'-' * len(head)}"


def table_row(r: EmailResult) -> str:
    when_dt = r.interview_datetime or r.deadline
    when = format_datetime(when_dt, r.timezone_ambiguous) if when_dt else "-"
    if r.gold_label is None:
        gold = ""
    else:
        gold = "ok" if r.label == r.gold_label else f"!{r.gold_label.value[:3]}"
    review = ",".join(r.review_reasons) if r.needs_review else ""
    cells = [
        r.id,
        r.label.value if r.label else "ERROR",
        f"{r.confidence:.2f}" if r.confidence is not None else "-",
        gold,
        r.company,
        r.role,
        when,
        review,
        r.draft.subject if r.draft else "",
    ]
    return "  ".join(
        f"{_cut(str(c) if c else '', w):<{w}}" for c, (_, w) in zip(cells, _COLUMNS, strict=True)
    )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(pct) - 1]


def summarize(results: list[EmailResult]) -> dict:
    n = len(results)
    usage = [u for r in results for u in r.llm_usage]
    costs = [r.cost_usd for r in results]
    known_costs = [c for c in costs if c is not None]
    labelled = [r for r in results if r.gold_label is not None]
    latencies = [r.latency_ms for r in results]
    return {
        "emails": n,
        "labels": dict(Counter(r.label.value if r.label else "error" for r in results)),
        "needs_review": sum(r.needs_review for r in results),
        "review_reasons": dict(Counter(x.value for r in results for x in r.review_reasons)),
        "drafts": sum(r.draft is not None for r in results),
        "errors": sum(bool(r.errors) for r in results),
        "label_accuracy_vs_gold": (
            round(sum(r.label == r.gold_label for r in labelled) / len(labelled), 3)
            if labelled
            else None
        ),
        "llm_calls": len(usage),
        "input_tokens": sum(u.input_tokens for u in usage),
        "output_tokens": sum(u.output_tokens for u in usage),
        "total_cost_usd": round(sum(known_costs), 6),
        "cost_per_email_usd": round(sum(known_costs) / n, 6) if n else 0.0,
        "unpriced_emails": sum(c is None for c in costs),
        "fallbacks": sum(u.fell_back for u in usage),
        "latency_ms_p50": round(_percentile(latencies, 50), 1),
        "latency_ms_p95": round(_percentile(latencies, 95), 1),
    }


def format_summary(s: dict) -> str:
    acc = s["label_accuracy_vs_gold"]
    lines = [
        f"emails: {s['emails']}   drafts: {s['drafts']}   needs review: {s['needs_review']}   "
        f"errors: {s['errors']}",
        "labels: " + ", ".join(f"{k}={v}" for k, v in sorted(s["labels"].items())),
    ]
    if s["review_reasons"]:
        lines.append(
            "review reasons: "
            + ", ".join(f"{k}={v}" for k, v in sorted(s["review_reasons"].items()))
        )
    if acc is not None:
        lines.append(f"label accuracy vs gold (informal, not the eval): {acc:.1%}")
    lines.append(
        f"LLM calls: {s['llm_calls']}   tokens in/out: {s['input_tokens']}/{s['output_tokens']}   "
        f"cost: ${s['total_cost_usd']:.4f} (${s['cost_per_email_usd']:.5f}/email)"
        + (f"   fallbacks: {s['fallbacks']}" if s["fallbacks"] else "")
        + (f"   UNPRICED: {s['unpriced_emails']}" if s["unpriced_emails"] else "")
    )
    lines.append(f"latency per email: p50 {s['latency_ms_p50']} ms, p95 {s['latency_ms_p95']} ms")
    return "\n".join(lines)
