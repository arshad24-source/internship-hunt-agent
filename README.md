# Internship Hunt Agent

A personal agentic workflow that reads job-related emails, classifies them, extracts key details,
updates an application tracker, and drafts replies. It never sends anything without human approval.

> Status: **Phase 1** (synthetic data + CLI pipeline). There's no Gmail access yet.

## Quick start

```bash
uv sync
uv run pytest
uv run python evals/generate.py --seed 42 --n 300
uv run python -m agent run --input evals/datasets/synthetic_v1.jsonl --limit 10 --fake-llm
```

For real LLM calls, copy `.env.example` to `.env`, set `ANTHROPIC_API_KEY`, and drop `--fake-llm`.

See [CLAUDE.md](CLAUDE.md) for the full design and [DECISIONS.md](DECISIONS.md) for design choices.
