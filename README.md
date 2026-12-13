# Internship Hunt Agent

A personal agentic workflow that reads job-related emails, classifies them, extracts key details,
updates an application tracker, and drafts replies. It never sends anything without human approval.

> Status: **Phase 1 complete**: synthetic data + CLI pipeline. No Gmail access, no sending.

## Pipeline (Phase 1)

```
classify (LLM) --job email--> extract (LLM) --> normalize (code) --> draft (LLM) --> report
     \--other / scam / failure--> report       \--failure--> report
```

- **classify**: label + confidence + scam signal. Code sends low confidence and suspected scams to review.
- **extract**: company, role, and date text copied verbatim. The LLM never computes dates.
- **normalize**: deterministic date parsing (timezone-ambiguity detection, day-first dates,
  date-only deadlines become end of day). Only keeps links that really appear in the email.
- **draft**: reply proposal built from code-verified facts. It goes to review if it mentions any
  address or link not in the original email. No drafts for rejections or scams.

## Quick start

```bash
uv sync
uv run pytest                                        # 216 tests, fully offline
uv run python evals/generate.py --seed 42 --n 300    # regenerate the synthetic dataset
uv run python -m agent run --input evals/datasets/synthetic_v1.jsonl --limit 10 --fake-llm
```

`--fake-llm` uses a keyword/regex baseline ([agent/baseline.py](agent/baseline.py)) instead of a
model. To use Claude, add credentials (`ant auth login`, or `ANTHROPIC_API_KEY` in `.env`, see
[.env.example](.env.example)) and drop `--fake-llm`. Results go to `runs/<timestamp>_<mode>.jsonl`
plus a `.summary.json` with cost, tokens and p50/p95 latency. Run files never contain email bodies.

Models, effort, thresholds and prices live in [config/settings.yaml](config/settings.yaml).
See [CLAUDE.md](CLAUDE.md) for the full design and [DECISIONS.md](DECISIONS.md) for design choices.
