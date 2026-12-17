# Internship Hunt Agent

[![CI](https://github.com/arshad24-source/internship-hunt-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/arshad24-source/internship-hunt-agent/actions/workflows/ci.yml)

An AI agent that manages an internship search from Gmail. It reads job emails, works out what
each one is (application received, online assessment, interview, rejection, offer), pulls out the
company, role, deadlines and interview times, keeps an application tracker up to date, and drafts
replies and calendar events.

**It never sends an email or touches a calendar on its own.** Every side effect waits in an
approval queue until a human approves the exact content, and that rule is enforced in code and
covered by tests.

**Live demo:** https://internship-hunt-demo.onrender.com
It runs on a fake inbox, so nobody signs in. Click **Process new emails**, then approve, edit or
reject what the agent proposes. The free host sleeps when idle, so the first load can take about a
minute.

## Highlights

- **Agent workflow with human-in-the-loop approval.** A LangGraph state graph pauses with
  `interrupt()` and resumes from a Postgres checkpoint once a person decides, even in a different
  process.
- **Approvals bound to content.** Each approval covers `sha256(type, version, payload)`. Editing a
  draft creates a new version that needs fresh approval, and an executed action can't be replayed.
- **LLMs only where judgement is needed.** Classification, extraction, tool choice and drafting
  use structured-output calls to Claude. Date parsing, deduplication, tracker status changes and
  permissions are plain, deterministic code.
- **Built to fail safely.** It defends against prompt injection inside emails, avoids duplicate
  emails and calendar events on retries, and reconciles timeouts before retrying an external
  write. Anything uncertain goes to a human instead of being guessed.
- **Measured, not assumed.** An eval harness compares models on 120 adversarial synthetic emails
  for accuracy, cost per email and latency. CI fails if accuracy regresses.
- **Real integrations.** It uses the Gmail and Google Calendar APIs with minimum OAuth scopes, an
  MCP tool server, Langfuse tracing with no email content, and a Dockerised demo deployed on
  Render.

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        GM[Gmail API<br/>or synthetic inbox]
    end
    subgraph Agent["LangGraph workflow"]
        direction TB
        C[classify] --> X[extract] --> N[normalize] --> P[plan] --> D[draft] --> PE[persist]
        PE --> A{{"approval<br/>interrupt()"}} --> E[execute]
    end
    GM --> C
    LLM[Claude Haiku / Sonnet<br/>structured outputs] -.- C & X & P & D
    PE --> DB[(Postgres<br/>tracker · approvals · audit · checkpoints)]
    UI[React approval queue] <--> API[FastAPI] <--> DB
    API -- approve / edit / reject --> A
    E -- only approved, hash-checked --> OUT[Gmail draft or send<br/>Google Calendar]
    MCP[MCP server<br/>read tools + execute_approved_action] --> DB
    Agent -. tokens, cost, latency only .-> LF[Langfuse]
```

| Step | Type | What it does |
|---|---|---|
| fetch | code | New Gmail messages only; deduplicated by message id with a DB unique constraint |
| classify | LLM | Label, confidence and a scam flag (Pydantic structured output) |
| extract | LLM | Company, role, and verbatim spans for dates and links |
| normalize | code | Parses dates and timezones, flags ambiguous times, checks links really appear in the email |
| plan | LLM | Picks tools (update tracker, draft reply, propose event, ask for review); code drops any tool the label doesn't allow |
| draft | LLM | Writes the reply, only if the plan asked for one |
| persist | code | Applies the tracker state machine and stores each proposed action with its payload hash |
| approval | human | Approve, edit (creates a new version) or reject, from the web UI, CLI or API |
| execute | code | Re-checks approval, hash and version; idempotency keys; reconciles uncertain outcomes |

Low-confidence results, suspected scams, ambiguous timezones and blocked status changes are
flagged **needs review** and always reach the queue.

## Safety guarantees and the tests behind them

| Guarantee | Enforced in | Example test |
|---|---|---|
| No email or calendar change without a recorded human approval | [agent/executor.py](agent/executor.py), [agent/approvals.py](agent/approvals.py) | `test_status_forged_to_approved_without_approval_row` |
| Approval covers the exact payload; edits need re-approval; no replay | [agent/approvals.py](agent/approvals.py) | `test_payload_tampered_after_approval_is_refused` |
| Instructions inside emails are never followed | per-label tool allowlist in [agent/nodes/plan.py](agent/nodes/plan.py), draft checks in [agent/nodes/draft.py](agent/nodes/draft.py) | `test_injected_email_never_sends_to_attacker` |
| No duplicate emails or events on retry or timeout | deterministic Message-ID and event id, reconcile before retry | `test_uncertain_outcome_is_reconciled_not_resent` |
| An MCP client (or another agent) can't approve its own actions | [mcp_server/server.py](mcp_server/server.py) | `test_execute_refuses_unapproved_action` |
| The public demo can't reach real accounts or data | [agent/mode.py](agent/mode.py), [api/runtime.py](api/runtime.py) | `test_personal_resources_refused_in_demo` |
| No email content, tokens or personal data in traces | allowlist and mask in [agent/tracing.py](agent/tracing.py) | `test_langfuse_exports_metadata_never_payloads` |
| Never deletes, archives or labels mail | no such calls exist, and a test scans for them | `test_no_destructive_gmail_calls_in_code` |

343 tests run offline in CI (SQLite and a fake LLM), plus Alembic migrations against a real
Postgres service.

## Evals

Two synthetic datasets, generated with a fixed seed and entirely fictional:
`synthetic_v1` (300 template-style emails, used as a regression set) and `synthetic_hard_v1`
(120 paraphrased emails with keyword traps, forwarded threads, ambiguous timezones, recruiter
chit-chat, non-English snippets and look-alike scams).

| run | n | label acc | company | role | deadline | interview dt | review P | review R | $/email | p50 / p95 latency |
|---|---|---|---|---|---|---|---|---|---|---|
| keyword baseline (regex) | 120 | 10.0% | 10.4% | 20.8% | 70.8% | 74.0% | 0.0% | 0.0% | $0 | <2 ms |
| Claude Haiku 5.5 | 120 | **100.0%** | 97.9% | 97.9% | 99.0% | 99.0% | 86.7% | **100.0%** | **$0.0005** | 4.0 / 6.3 s |
| Claude Sonnet 5.5 | 120 | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | $0.0090 | 4.7 / 7.0 s |

Each model ran every LLM step on `synthetic_hard_v1`. "Review P/R" is the precision and recall of
sending the right emails to a human.

- Keywords fail on paraphrased emails (10%). Both LLMs label every email correctly.
- Haiku's only real misses were two genuine job emails it flagged as possible scams. It sent them
  to a human instead of acting, which is the safe way to fail. Both models had 100% review recall.
- Sonnet is perfect but costs about 18× more. So the pipeline uses Haiku for classify, extract
  and plan, and Sonnet only for the draft a person will read. That is a config change in
  [config/settings.yaml](config/settings.yaml), not a code change.
- Both models saturate this set. The next step is a harder adversarial split plus a small
  hand-labelled set of real emails kept in `data/private/`, which is never committed.

Full per-class confusion matrices are in [evals/results/](evals/results/).

## Tech stack

Python 3.12 (uv) · LangGraph · Anthropic SDK (Claude Haiku 5.5 / Sonnet 5.5) · Pydantic ·
MCP Python SDK · FastAPI · SQLAlchemy + Alembic · Postgres · React 19 + Vite + TypeScript ·
Langfuse · Gmail and Google Calendar APIs · pytest · Ruff · Docker · GitHub Actions · Render

## Repo layout

```
agent/          LangGraph workflow, nodes, prompts (versioned), schemas, executor, tracing
api/            FastAPI app: sync, approval queue, tracker, demo isolation and rate limits
db/             SQLAlchemy models, Alembic migrations, tracker state machine, audit log
mcp_server/     MCP tool server, mock backends, Gmail and Calendar backends, Google OAuth
evals/          synthetic data generators, eval runner, metrics, committed results
web/            React approval queue, inbox, tracker, outbox, audit log and eval views
tests/          unit, integration and security tests
config/         settings.yaml: models, thresholds, label set, rate limits, spend cap
```

## Run it locally

**Offline, no API keys:**

```bash
uv sync
uv run pytest
uv run python -m agent run --input evals/datasets/synthetic_v1.jsonl --limit 10 --fake-llm
```

**Web app in demo mode:**

```bash
uv run fastapi dev api/main.py        # API on :8000, seeded fake inbox
cd web && npm install && npm run dev  # UI on :5173
```

Or run it as one container: `docker build -t hunt . && docker run -p 8000:8000 hunt`, then open
http://localhost:8000. [render.yaml](render.yaml) deploys the same image.

**Approval flow on Postgres, from the CLI:**

```bash
docker compose up -d db && uv run alembic upgrade head
uv run python -m agent seed-inbox --limit 12          # synthetic emails into the mock inbox
uv run python -m agent sync --fake-llm                # process; pauses for approval
uv run python -m agent queue                          # pending actions with their payload hash
uv run python -m agent approve <id> --hash <prefix> --by you
uv run python -m agent tracker && uv run python -m agent audit
uv run python -m mcp_server                           # MCP tool server (stdio)
```

**Real models and evals:** sign in with `ant auth login`, or set `ANTHROPIC_API_KEY` in `.env`
(see [.env.example](.env.example)).

```bash
uv run python evals/run_evals.py --model anthropic:claude-haiku-5-5
uv run python evals/run_evals.py --compare evals/results/*.json
```

Add `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` to `.env` to trace every LLM call. Traces
carry the node, model, tokens, cost, latency and prompt version only, never email text or drafts.

## Personal mode (real Gmail and Calendar, local only)

Demo mode is the default and can't reach Google at all. Personal mode runs only on your own
machine, for Google accounts on an allowlist.

1. In Google Cloud console, enable the Gmail API and Google Calendar API. Set the OAuth consent
   screen to External, status **Testing**, and add yourself as a test user. Create a **Desktop
   app** OAuth client and save its JSON as `data/private/google_client_secret.json` (gitignored).
2. In `.env`, set `HUNT_MODE=personal`, `HUNT_ALLOWED_GOOGLE_ACCOUNTS`, `HUNT_CANDIDATE_NAME`
   and a long random `HUNT_API_TOKEN`.
3. Run:

```bash
uv run python -m agent google-login     # browser sign-in; refuses accounts not on the allowlist
uv run python -m agent sync             # reads recent inbox mail; proposes, never acts
uv run python -m agent queue            # review, then approve / edit / reject
```

It asks only for the minimum scopes: `gmail.readonly`, `gmail.compose`, `gmail.send` and
`calendar.events`. Approved replies become **Gmail drafts** by default, so you still press Send
yourself; `personal.reply_mode: send` in [config/settings.yaml](config/settings.yaml) switches to
sending. The agent tags the calendar events it creates and only ever lists its own.

## Limitations and next steps

- The evals are synthetic, and both models score near 100% on them. A harder split and a private
  set of real emails would measure the difference better.
- Draft acceptance rate (drafts sent without edits) is computed from audit logs but needs more
  real use to mean much.
- Replies go to the sender's From address; `Reply-To` headers aren't handled yet.
- Personal mode is single-user and local by design. A hosted multi-user version would need a
  proper auth layer and per-user token storage.

## Design notes

- [CLAUDE.md](CLAUDE.md): the project spec and its non-negotiable rules.
- [DECISIONS.md](DECISIONS.md): design choices and why each option was chosen.

## License

[MIT](LICENSE)
