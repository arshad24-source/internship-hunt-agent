"""CLI: run the Phase 1 pipeline over a JSONL file of emails.

    uv run python -m agent run --input evals/datasets/synthetic_v1.jsonl --limit 10 --fake-llm

Phase 1 never sends anything: drafts are printed and written to runs/<timestamp>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from agent.baseline import baseline_llm
from agent.config import REPO_ROOT, get_settings
from agent.graph import build_graph
from agent.llm import LLMClient, LLMRouter
from agent.report import (
    EmailResult,
    format_summary,
    summarize,
    table_header,
    table_row,
    to_result,
)
from agent.schemas import EmailRecord
from agent.state import initial_state
from agent.tracing import get_tracer

DEFAULT_OUT_DIR = REPO_ROOT / "runs"


def load_emails(path: Path, offset: int = 0, limit: int | None = None,
                ids: list[str] | None = None) -> list[EmailRecord]:  # fmt: skip
    records = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                records.append(EmailRecord.model_validate_json(line))
            except ValueError as e:
                msg = f"{path}:{line_no}: invalid email record ({e.__class__.__name__})"
                raise SystemExit(msg) from None
    if ids:
        wanted = set(ids)
        records = [r for r in records if r.id in wanted]
    records = records[offset:]
    return records[:limit] if limit is not None else records


def run_pipeline(emails: list[EmailRecord], llm: LLMClient, out_path: Path,
                 echo: bool = True) -> list[EmailResult]:  # fmt: skip
    settings = get_settings()
    graph = build_graph(llm, settings)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[EmailResult] = []
    if echo:
        print(table_header())
    with out_path.open("w", encoding="utf-8", newline="\n") as out:
        for email in emails:
            start = time.perf_counter()
            with get_tracer().email(email.id):
                state = graph.invoke(initial_state(email))
            result = to_result(state, (time.perf_counter() - start) * 1000)
            results.append(result)
            out.write(result.model_dump_json() + "\n")
            out.flush()  # keep partial results if a long real run is interrupted
            if echo:
                print(table_row(result), flush=True)
    get_tracer().flush()
    return results


def cmd_run(args: argparse.Namespace) -> int:
    emails = load_emails(args.input, args.offset, args.limit, args.ids)
    if not emails:
        print("no emails selected", file=sys.stderr)
        return 1
    mode = "fake" if args.fake_llm else "live"
    llm: LLMClient = baseline_llm() if args.fake_llm else LLMRouter(get_settings())
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.out_dir / f"{stamp}_{mode}.jsonl"

    print(f"mode: {mode}   emails: {len(emails)}   output: {out_path}\n")
    results = run_pipeline(emails, llm, out_path)
    summary = summarize(results)
    print("\n" + format_summary(summary))
    out_path.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to cp1252, which can't print the non-English test emails.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        prog="python -m agent",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the pipeline over a JSONL file of emails")
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--offset", type=int, default=0)
    run.add_argument("--ids", type=lambda s: s.split(","), default=None,
                     help="comma-separated email ids to run")  # fmt: skip
    run.add_argument("--fake-llm", action="store_true",
                     help="use the offline keyword baseline instead of a real model")  # fmt: skip
    run.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    run.set_defaults(func=cmd_run)

    from agent.cli_workflow import register

    register(sub)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
