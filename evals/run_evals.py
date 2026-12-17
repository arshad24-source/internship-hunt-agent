"""Eval harness: run the analysis pipeline over a labelled dataset and score it against gold.

Examples:
    # Offline, no key: the keyword baseline (the "does the LLM beat regexes?" row)
    uv run python evals/run_evals.py --baseline

    # One model for every node (cheap vs strong comparison)
    uv run python evals/run_evals.py --model anthropic:claude-haiku-5-5
    uv run python evals/run_evals.py --model anthropic:claude-sonnet-5-5

    # The configured per-node mix from config/settings.yaml
    uv run python evals/run_evals.py --configured

    # Comparison table from saved results (goes in the README)
    uv run python evals/run_evals.py --compare evals/results/*.json

    # CI gate: fail if accuracy dropped more than --max-drop vs evals/results/baseline.json
    uv run python evals/run_evals.py --baseline --limit 40 --check-baseline

Writes evals/results/<name>__<dataset>.json (summary only, committed) and the per-email
predictions to runs/ (gitignored). Neither contains email bodies.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent.baseline import baseline_llm
from agent.config import REPO_ROOT, Settings, get_settings
from agent.graph import build_graph
from agent.llm import LLMClient, LLMRouter
from agent.report import EmailResult, to_result
from agent.schemas import EmailRecord
from agent.state import initial_state
from agent.tracing import get_tracer
from evals.metrics import EXTRACTION_FIELDS, Pair, compute

DATASETS = REPO_ROOT / "evals" / "datasets"
RESULTS = REPO_ROOT / "evals" / "results"
DEFAULT_DATASET = DATASETS / "synthetic_hard_v1.jsonl"
BASELINE_FILE = RESULTS / "baseline.json"
GATED_METRICS = ("classification.accuracy", *(f"extraction.{f}" for f in EXTRACTION_FIELDS))


# --- running -----------------------------------------------------------------------------------


def load_dataset(path: Path, limit: int | None) -> list[EmailRecord]:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    records = [EmailRecord.model_validate_json(ln) for ln in lines]
    missing = [r.id for r in records if r.gold is None]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} records have no gold labels (e.g. {missing[0]})")
    return records[:limit] if limit else records


def override_model(settings: Settings, spec: str, nodes: list[str]) -> Settings:
    """Run every listed node on one model. Refusal fallback is kept only where supported."""
    supports_fallback = "haiku" not in spec
    updated = {
        n: settings.nodes.get(n).model_copy(
            update={
                "model": spec,
                "refusal_fallback": settings.nodes.get(n).refusal_fallback and supports_fallback,
            }
        )
        for n in nodes
    }
    if spec not in settings.pricing_usd_per_mtok:
        print(f"warning: no pricing for {spec}; cost will be reported as unknown", file=sys.stderr)
    return settings.model_copy(update={"nodes": settings.nodes.model_copy(update=updated)})


def run(
    records: list[EmailRecord], llm: LLMClient, settings: Settings, workers: int,
    max_cost_usd: float | None,
) -> list[EmailResult]:  # fmt: skip
    graph = build_graph(llm, settings)
    tracer = get_tracer()
    spent = 0.0
    stop = False

    def one(email: EmailRecord) -> EmailResult | None:
        if stop:
            return None
        start = time.perf_counter()
        with tracer.email(email.id):
            state = graph.invoke(initial_state(email))
        return to_result(state, (time.perf_counter() - start) * 1000)

    results: list[EmailResult] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, res in enumerate(pool.map(one, records), start=1):
            if res is None:
                continue
            results.append(res)
            spent += res.cost_usd or 0.0
            if max_cost_usd is not None and spent > max_cost_usd and not stop:
                stop = True
                print(f"\nspend cap ${max_cost_usd:.2f} reached after {i} emails; stopping",
                      file=sys.stderr)  # fmt: skip
            if i % 10 == 0 or i == len(records):
                print(f"  {i}/{len(records)}  spent ${spent:.4f}", file=sys.stderr, flush=True)
    tracer.flush()
    return results


# --- acceptance rate (from production audit data, not the dataset) ------------------------------


def draft_acceptance(db_url: str) -> dict[str, Any]:
    """Share of decided reply drafts that were sent without edits (still version 1)."""
    from sqlalchemy import select

    from db.models import Action
    from db.session import make_engine, make_session_factory

    factory = make_session_factory(make_engine(db_url))
    with factory() as s:
        rows = s.execute(
            select(Action.status, Action.version).where(Action.type == "send_email")
        ).all()
    decided = [(st, v) for st, v in rows if st in ("executed", "rejected")]
    sent_unedited = sum(1 for st, v in decided if st == "executed" and v == 1)
    return {
        "rate": round(sent_unedited / len(decided), 4) if decided else None,
        "sent_unedited": sent_unedited,
        "sent_edited": sum(1 for st, v in decided if st == "executed" and v > 1),
        "rejected": sum(1 for st, _ in decided if st == "rejected"),
    }


# --- reporting ---------------------------------------------------------------------------------


def _get(d: dict, dotted: str) -> Any:
    for part in dotted.split("."):
        d = d.get(part) if isinstance(d, dict) else None
    return d


def _fmt(v: Any, pct: bool = True) -> str:
    if v is None:
        return "n/a"
    return f"{v * 100:.1f}%" if pct else str(v)


def markdown(result: dict[str, Any]) -> str:
    m = result["metrics"]
    c, x, r, cl = m["classification"], m["extraction"], m["routing"], m["cost_latency"]
    acc = result.get("draft_acceptance") or {}
    lines = [
        f"## {result['name']} on `{result['dataset']}` (n={m['n']})",
        "",
        f"- model: `{result['model']}`   git: `{result.get('git_sha') or '-'}`   "
        f"run: {result['timestamp']}",
        "",
        "| metric | value |",
        "|---|---|",
        f"| classification accuracy | {_fmt(c['accuracy'])} |",
        *[f"| extraction: {f} | {_fmt(x[f])} |" for f in EXTRACTION_FIELDS],
        f"| review routing precision | {_fmt(r['precision'])} |",
        f"| review routing recall | {_fmt(r['recall'])} |",
        f"| draft acceptance (prod audit log) | {_fmt(acc.get('rate'))} |",
        f"| cost per email (USD) | {_fmt(cl['cost_per_email_usd'], pct=False)} |",
        f"| latency p50 / p95 (ms) | {cl['latency_p50_ms']} / {cl['latency_p95_ms']} |",
        "",
        "Confusion matrix (rows = gold, columns = predicted):",
        "",
    ]
    cm = c["confusion_matrix"]
    cols = list(next(iter(cm.values())).keys())
    lines.append("| gold \\ pred | " + " | ".join(cols) + " |")
    lines.append("|---" * (len(cols) + 1) + "|")
    for g, row in cm.items():
        lines.append(f"| {g} | " + " | ".join(str(row[p]) for p in cols) + " |")
    if m["edge_cases"]:
        lines += ["", "Label accuracy by edge case:", ""]
        lines += [f"- {k}: {_fmt(v['label_accuracy'])} (n={v['n']})"
                  for k, v in m["edge_cases"].items()]  # fmt: skip
    return "\n".join(lines) + "\n"


def comparison_table(results: list[dict[str, Any]]) -> str:
    head = ("| run | dataset | n | label acc | company | role | deadline | interview dt | "
            "review P | review R | $/email | p50 ms | p95 ms |")  # fmt: skip
    lines = [head, "|" + "---|" * 13]
    for res in sorted(results, key=lambda r: (r["dataset"], r["name"])):
        m = res["metrics"]
        x, r, cl = m["extraction"], m["routing"], m["cost_latency"]
        cost = cl["cost_per_email_usd"]
        lines.append(
            f"| {res['name']} | {res['dataset']} | {m['n']} | "
            f"{_fmt(m['classification']['accuracy'])} | {_fmt(x['company'])} | "
            f"{_fmt(x['role'])} | {_fmt(x['deadline'])} | {_fmt(x['interview_datetime'])} | "
            f"{_fmt(r['precision'])} | {_fmt(r['recall'])} | "
            f"{'n/a' if cost is None else f'{cost:.5f}'} | {cl['latency_p50_ms']} | "
            f"{cl['latency_p95_ms']} |"
        )
    return "\n".join(lines) + "\n"


def baseline_key(name: str, dataset: str, limit: int | None) -> str:
    return f"{name}@{dataset}" + (f"[:{limit}]" if limit else "")


def check_baseline(result: dict[str, Any], key: str, max_drop: float, path: Path) -> list[str]:
    """Return a list of regressions (empty if OK)."""
    if not path.exists():
        return [f"{path} not found; run with --update-baseline first"]
    baseline = json.loads(path.read_text(encoding="utf-8"))
    if key not in baseline:
        return [f"no baseline entry {key!r} in {path}"]
    failures = []
    for metric in GATED_METRICS:
        before, now = baseline[key].get(metric), _get(result["metrics"], metric)
        if before is None or now is None:
            continue
        if before - now > max_drop:
            failures.append(f"{metric}: {before:.3f} -> {now:.3f} (drop > {max_drop})")
    return failures


def update_baseline(result: dict[str, Any], key: str, path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[key] = {m: _get(result["metrics"], m) for m in GATED_METRICS}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8",
                    newline="\n")


def _git_sha() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, cwd=REPO_ROOT, check=True)  # fmt: skip
        return out.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


# --- CLI ---------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    who = p.add_mutually_exclusive_group()
    who.add_argument("--baseline", action="store_true", help="keyword baseline, no API calls")
    who.add_argument("--model", help='"<provider>:<model>" for every node, e.g. '
                     "anthropic:claude-haiku-5-5")  # fmt: skip
    who.add_argument("--configured", action="store_true", help="per-node models from settings")
    who.add_argument("--compare", nargs="+", type=Path, help="result JSON files to tabulate")
    p.add_argument("--nodes", default="classify,extract,draft",
                   help="nodes --model applies to (default: classify,extract,draft)")
    p.add_argument("--name", help="run name (default derived from model)")
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-cost-usd", type=float, default=5.0, help="stop a live run past this")
    p.add_argument("--acceptance-db", help="DB URL to read draft acceptance from (prod audit)")
    p.add_argument("--out-dir", type=Path, default=RESULTS)
    p.add_argument("--check-baseline", nargs="?", const=BASELINE_FILE, type=Path)
    p.add_argument("--max-drop", type=float, default=0.02)
    p.add_argument("--update-baseline", nargs="?", const=BASELINE_FILE, type=Path)
    p.add_argument("--no-write", action="store_true", help="don't write result files")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = _parser().parse_args(argv)

    if args.compare:
        results = [json.loads(p.read_text(encoding="utf-8")) for p in args.compare
                   if p.name != BASELINE_FILE.name]  # fmt: skip
        table = comparison_table(results)
        print(table)
        if not args.no_write:
            (args.out_dir / "comparison.md").write_text(table, encoding="utf-8", newline="\n")
        return 0

    settings = get_settings()
    llm: LLMClient
    if args.baseline:
        name, model, llm = "keyword-baseline", "none (regex)", baseline_llm()
    elif args.model:
        settings = override_model(settings, args.model, args.nodes.split(","))
        name, model = args.model.split(":", 1)[1], args.model
        llm = LLMRouter(settings)
    elif args.configured:
        name = "configured"
        model = ", ".join(f"{n}={settings.nodes.get(n).model}" for n in ("classify", "extract",
                                                                          "draft"))  # fmt: skip
        llm = LLMRouter(settings)
    else:
        _parser().error("choose --baseline, --model, --configured or --compare")
    name = args.name or name

    records = load_dataset(args.dataset, args.limit)
    dataset = args.dataset.stem
    print(f"eval: {name} on {dataset} (n={len(records)})", file=sys.stderr)
    preds = run(records, llm, settings, 1 if args.baseline else args.workers,
                None if args.baseline else args.max_cost_usd)  # fmt: skip
    by_id = {r.id: r for r in records}
    pairs = [Pair(by_id[p.id], p) for p in preds]

    result: dict[str, Any] = {
        "name": name,
        "model": model,
        "dataset": dataset,
        "limit": args.limit,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "prompt_versions": sorted({f"{u.node}:v{u.prompt_version}" for p in preds
                                   for u in p.llm_usage}),  # fmt: skip
        "metrics": compute(pairs),
        "draft_acceptance": draft_acceptance(args.acceptance_db) if args.acceptance_db else None,
    }
    md = markdown(result)
    print(md)

    if not args.no_write:
        stem = f"{name}__{dataset}" + (f"__n{args.limit}" if args.limit else "")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n",
                                                   encoding="utf-8", newline="\n")  # fmt: skip
        (args.out_dir / f"{stem}.md").write_text(md, encoding="utf-8", newline="\n")
        runs = REPO_ROOT / "runs"
        runs.mkdir(exist_ok=True)
        with (runs / f"eval_{stem}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for p in preds:
                f.write(p.model_dump_json(exclude={"draft"}) + "\n")

    key = baseline_key(name, dataset, args.limit)
    if args.update_baseline:
        update_baseline(result, key, args.update_baseline)
        print(f"baseline updated: {key}", file=sys.stderr)
    if args.check_baseline:
        failures = check_baseline(result, key, args.max_drop, args.check_baseline)
        if failures:
            print("EVAL REGRESSION:\n  " + "\n  ".join(failures), file=sys.stderr)
            return 1
        print(f"eval gate OK ({key}, max drop {args.max_drop})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
