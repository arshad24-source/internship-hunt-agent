# Internship Hunt Agent

A personal agentic workflow that reads job-related emails, classifies them, extracts key details,
updates an application tracker, drafts replies and proposes calendar events. **It never sends
email or touches a calendar without a human approval recorded in the database.**

**Live demo:** https://internship-hunt-demo.onrender.com: a fake inbox, so click "Process new
emails" and then approve or reject in the queue. On the free tier the first load can take ~1 minute.

> Status: Phases 1–5 done: synthetic data, LangGraph workflow with approval interrupt, Postgres
> tracker and audit log, MCP server with mocked Gmail and Calendar, eval harness, Langfuse tracing,
> FastAPI + React approval UI, a Docker image for the public demo, and personal mode with real
> Gmail and Google Calendar.

## Workflow

```
fetch_new_emails (dedup by Gmail id, unique constraint)
  -> classify   (LLM, structured: label + confidence + scam flag)
  -> extract    (LLM, structured: company, role, verbatim date/link spans)
  -> normalize  (code: date parsing, timezone ambiguity, link verification)
  -> plan       (LLM picks tools; code drops any tool the label doesn't allow)
  -> draft      (LLM, only if the plan chose draft_reply)
  -> persist    (code: tracker state machine, propose actions bound to a payload hash)
  -> approval   (interrupt(): waits for human approve / edit / reject in the DB)
  -> execute    (only approved actions; re-verifies hash + version; idempotency keys)
  -> audit_log
```

- Low-confidence results, suspected scams, timezone-ambiguous times and blocked tracker transitions
  are flagged **needs review**. Nothing is guessed silently.
- Tracker status changes follow a fixed state machine in [db/tracker.py](db/tracker.py)
  (for example a rejection can't move back to `applied`).
- Approvals are bound to `sha256(type, version, payload)`. Editing an action bumps its version and
  needs fresh approval, and replaying an executed action is refused.
- Email text is untrusted data: it sits inside delimiters in prompts, outputs are
  schema-constrained, and tool permissions are enforced in code.

## Quick start (offline, no keys)

```bash
uv sync
uv run pytest                                         # full suite, offline (SQLite + fake LLM)
uv run python -m agent run --input evals/datasets/synthetic_v1.jsonl --limit 10 --fake-llm
uv run python evals/run_evals.py --baseline           # eval the keyword baseline
```

## Approval workflow (Postgres)

```bash
docker compose up -d db
uv run alembic upgrade head
uv run python -m agent seed-inbox --limit 12          # seed the mock Gmail inbox (synthetic)
uv run python -m agent sync --fake-llm                # process new emails; pauses for approval
uv run python -m agent queue                          # pending actions with their payload hash
uv run python -m agent approve <id> --hash <prefix> --by you
uv run python -m agent tracker                        # application tracker
uv run python -m agent audit                          # audit log
uv run python -m mcp_server                           # MCP tool server (stdio)
```

## Web app (approval queue, inbox, tracker, outbox, audit, evals)

```bash
uv run fastapi dev api/main.py        # API on :8000, demo mode, seeded fake inbox
cd web && npm install && npm run dev  # UI on :5173 (proxies /api to :8000)
```

Or as one container: `docker build -t hunt . && docker run -p 8000:8000 hunt`, then open
http://localhost:8000. [render.yaml](render.yaml) deploys the same image as the public demo.

**Demo mode** (default, `HUNT_MODE=demo`) runs on synthetic emails with its own database and mock
mailbox and calendar. It can't reach Google, it refuses to share the personal database, it
rate-limits writes, and it caps LLM spend per day. These rules are enforced in
[api/runtime.py](api/runtime.py), not the UI. All visitors share one demo inbox, and "Reset demo"
restores it. **Personal mode** needs `HUNT_API_TOKEN`.

## Personal mode (your real Gmail + Calendar, local only)

1. In Google Cloud console:
   - Create a project and enable the **Gmail API** and **Google Calendar API**.
   - Set up the OAuth consent screen: External, status **Testing**, and add yourself as a test
     user.
   - Create an **OAuth client ID (Desktop app)** and save the JSON as
     `data/private/google_client_secret.json`.
2. In `.env`: set `HUNT_MODE=personal`, `HUNT_ALLOWED_GOOGLE_ACCOUNTS=<your address>`, and a
   long random `HUNT_API_TOKEN`.
3. Connect, then run the workflow:

```bash
uv run python -m agent google-login     # browser sign-in; refuses non-allowlisted accounts
uv run python -m agent google-status
uv run python -m agent sync --limit 5   # reads recent inbox mail; proposes, never acts
uv run python -m agent queue            # review, then approve / edit / reject
```

Scopes are the minimum: `gmail.readonly`, `gmail.compose`, `gmail.send`, `calendar.events`. The
agent never deletes, archives or labels mail. Approved replies become **Gmail drafts** by
default (`personal.reply_mode` in [config/settings.yaml](config/settings.yaml)). Calendar events
are tagged so the agent only ever lists its own.

## Evals

```bash
uv run python evals/run_evals.py --baseline                          # regex baseline
uv run python evals/run_evals.py --model anthropic:claude-haiku-5-5  # cheap
uv run python evals/run_evals.py --model anthropic:claude-sonnet-5-5 # strong
uv run python evals/run_evals.py --compare evals/results/*.json      # comparison table
```

Two synthetic datasets, both generated with a fixed seed and fully fictional:
`synthetic_v1` (300 emails, template-shaped, used as a regression set) and `synthetic_hard_v1`
(120 paraphrased emails with keyword traps, used for model comparison).
Metrics: classification accuracy and confusion matrix, per-field extraction accuracy,
review-routing precision/recall, draft acceptance rate (from production audit data),
cost per email, and p50/p95 latency. CI fails if accuracy drops more than 2 points from
[evals/results/baseline.json](evals/results/baseline.json).

| run | dataset | n | label acc | company | role | deadline | interview dt | review P | review R | $/email | p50 / p95 latency |
|---|---|---|---|---|---|---|---|---|---|---|---|
| keyword baseline (regex) | hard | 120 | 10.0% | 10.4% | 20.8% | 70.8% | 74.0% | 0.0% | 0.0% | $0 | <2 ms |
| Claude Haiku 5.5 | hard | 120 | **100.0%** | 97.9% | 97.9% | 99.0% | 99.0% | 86.7% | **100.0%** | **$0.0005** | 4.0 / 6.3 s |
| Claude Sonnet 5.5 | hard | 120 | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | $0.0090 | 4.7 / 7.0 s |

(Each model runs every LLM step: classify, extract, draft. Run on 2026-12-17.)

What this shows:
- Keywords fail on paraphrased emails (10% accuracy). Both LLMs get every label right.
- Haiku's only real misses were two genuine job emails it flagged as possible scams. It sent
  them to human review instead of acting, so that is the safe way to fail. Review recall is
  100% for both models: every email that needed a human was flagged.
- Sonnet is perfect but costs about 18× more per email. That's why the configured pipeline uses
  Haiku for classify, extract and plan, and Sonnet only for the draft that a human reads.
- Limitation: both models saturate this synthetic set, so it can't separate them further. The
  next step is a harder adversarial split and a small hand-labelled real set kept in
  `data/private/`, never committed.

## Tracing

Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` to trace every LLM call in Langfuse.
Traces carry only node, model, tokens, cost, latency and prompt version, grouped per email by a
hashed id. Prompts, email text and drafts are never sent ([agent/tracing.py](agent/tracing.py)).

## Credentials

Real model runs: `ant auth login` (browser sign-in) or `ANTHROPIC_API_KEY` in `.env`.
See [.env.example](.env.example). Models, effort, thresholds and prices live in
[config/settings.yaml](config/settings.yaml).

See [CLAUDE.md](CLAUDE.md) for the full design and [DECISIONS.md](DECISIONS.md) for design choices.
