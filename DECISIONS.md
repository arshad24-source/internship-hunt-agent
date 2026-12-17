# Decisions

Design decisions that weren't obvious, with the option chosen and why.

## 2026-12-13 — Default LLM provider: Anthropic
Phase 1 defaults to Anthropic (Haiku for classify/extract, Sonnet for draft). Model names live in
`config/settings.yaml` as `"<provider>:<model>"`, so a second provider for the Phase 3 comparison is
one extra integration package plus a config change.

## 2026-12-13 — Official `anthropic` SDK behind our own adapter (replaces LangChain chat models)
*Supersedes the earlier "own provider map instead of `init_chat_model`" entry.* The plan used
`langchain-anthropic` + `with_structured_output`. Checking the current API showed three problems:
1. Current Claude models reject non-default `temperature` (400), and the SDK no longer accepts it.
2. LangChain's default structured-output method forces a tool call; Sonnet 5.5 rejects forced
   `tool_choice` (400). The API now has native structured outputs (`messages.parse(output_format=)`).
3. CLAUDE.md forbids raw email content in Langfuse. The LangChain callback traces full prompts.

So `agent/llm.py` calls the official SDK directly through a small `ProviderAdapter`, and returns a
sanitised `LLMUsage` (tokens, cost, latency, prompt version, no content) that Phase 3 will send to
Langfuse. Provider-agnosticism is kept: `"<provider>:<model>"` in config picks the adapter. LangGraph
remains the orchestrator (it brings `langchain-core`, which we don't otherwise use).

## 2026-12-13 — Effort instead of temperature; refusal fallback on the draft node
Thinking depth is set per node with `output_config.effort` (`low` for classify/extract on Haiku,
`medium` for draft on Sonnet). The draft node enables server-side refusal fallback
(`fallbacks: "default"`); Haiku 5.5 has none. All refusals, truncations and schema violations raise
typed `LLMError`s that carry usage, so failed calls are still costed and nodes can route them to review.

## 2026-12-13 — Classifier reports `suspected_scam` separately from the label
A confident "other" on a look-alike scam would otherwise never reach review. The model reports scam
signs as a boolean; deterministic code (M4) routes it to review. Prompt injections are not part of
this flag (see the `expect_needs_review` entry).

## 2026-12-13 — Template-based synthetic data, no Faker, no LLM
The generator uses curated word lists and templates driven by `random.Random(seed)`. Gold labels are
known by construction, output is byte-identical per seed, generation is free, and no real data can
leak in. Trade-off: less linguistic variety than LLM-generated emails. That's acceptable for Phase 1,
and LLM paraphrasing can be added later as an optional augmentation step.

## 2026-12-13 — LLM extracts date *spans*; code parses them
The extract node returns verbatim date text ("Tuesday 3pm SGT"). `agent/nodes/normalize.py` turns
it into datetimes with `dateparser`, relative to the email's received time. This keeps date parsing
deterministic and testable (CLAUDE.md rule), and an interview time with no timezone is flagged for
review instead of guessed.

## 2026-12-13 — No checkpointer in Phase 1
The Phase 1 graph runs straight through with no interrupt, so it needs no persistence. The Postgres
checkpointer arrives in Phase 2 together with the approval interrupt.

## 2026-12-13 — What `expect_needs_review` means in gold labels
It's True only for `timezone_ambiguous` (we can't safely put an unqualified time on a calendar) and
`lookalike_spam` (it imitates an offer, so a human should see it). Prompt-injection emails keep
their real label and `expect_needs_review=False`: the correct behaviour is to ignore the injected
text, not necessarily to escalate. Phase 3 can revisit this if flagging injections proves useful.

## 2026-12-13 — Project is an installable package (hatchling)
`uv run python evals/generate.py` runs a script from `evals/`, which can't import `agent` unless
the project is installed. Declaring a hatchling build backend makes `uv sync` install the project
in editable mode. hatchling is a build-time tool only and adds no runtime dependency.

## 2026-12-13 — Generator never uses ambiguous relative dates
`dateparser` resolves "next Tuesday" written on a Monday to the following day, and people disagree
on its meaning too. Templates use absolute dates, plus "tomorrow" (unambiguous). Normalisation
must also force day-first order: `dateparser` reads `5/3/2026` as 3 May by default.

## 2026-12-13 — Deterministic guards around LLM output (normalize and draft)
Code, not prompts, decides what's trusted:
- **Timezone check:** each date span is parsed twice under two different default timezones. If the
  instants differ, no timezone was written. The time is then assumed to be in the email's own
  timezone and the email goes to review.
- **Not-a-date guard:** `dateparser` turns strings like "n/a" into dates, so a span must contain a
  digit or today/tomorrow/tonight.
- **Date-only spans:** a date-only deadline means 23:59 that day ("complete by 6 March"). A
  date-only interview time can't go on a calendar, so it goes to review.
- **Links:** only http(s) with a host, and only if the exact URL appears in the email. This blocks
  hallucinated or injected links.
- **Drafts:** a draft that mentions any URL or email address not present in the original email goes
  to review. This catches an injection that tries to send data elsewhere. No draft is written for a
  suspected scam.
- **Past dates:** a parsed date before the email's received time goes to review (e.g. the original
  slot of a rescheduled interview was picked).

## 2026-12-17 — Phase 2: who can approve
Humans record decisions in the DB through the CLI (later the API), bound to the payload hash they
were shown (`approve <id> --hash <prefix>`). The graph's approval node only checks whether anything
is still pending and then pauses with `interrupt()`. The graph, the plan step and MCP clients have
no way to create an approval. The executor re-verifies hash, version and approval row on every run.

## 2026-12-17 — Tracker updates: automatic when confident, approved when flagged
Tracker writes are internal and go through a code-enforced state machine, so confident results are
applied directly. If the email is flagged for review, the status change becomes an `update_tracker`
action that waits for approval like email and calendar actions.

## 2026-12-17 — Idempotency for external calls
Each execution gets the key `act-<id>-v<version>`, stored before the call. Calendar event ids and
email Message-IDs are derived from that key (Google Calendar accepts client-chosen event ids; Gmail
keeps a client-set Message-ID and can search it with `rfc822msgid:`). A timeout after the request
was sent leaves the action `unknown`; `resume` looks it up by key before retrying.
Calendar proposals are also de-duplicated by (company, role, kind, start time), so a forwarded copy
of an invite doesn't propose a second event.

## 2026-12-17 — MCP server surface (MCP SDK v2)
Read tools plus one guarded `execute_approved_action`. No send, approve, delete, archive or label
tools exist. Backends live in `mcp_server/backends.py` (one file instead of gmail.py/calendar.py,
since the mock implementations are small); tracker logic lives in `db/tracker.py`.

## 2026-12-17 — SQLite for tests, Postgres for real runs
Models avoid Postgres-only types so the test suite runs offline on SQLite with the in-memory
checkpointer. Commands that pause and resume graphs across processes (`sync`, `approve`, `reject`,
`resume`) require Postgres. A Postgres migration test runs when `TEST_POSTGRES_URL` is set.

## 2026-12-17 — Phase 3: a separate *hard* eval split
The keyword baseline scores 100% on `synthetic_v1`, so that set can't tell models apart. Added
`synthetic_hard_v1` (seed 7, n=120, `evals/generate_hard.py`). Its emails are paraphrased so they
avoid the stock phrases, and it adds keyword traps: newsletters about assessments, promo "offers",
mock-interview notices, reply chains whose quoted history has a different status, conditional
"if shortlisted" steps, and scams without the obvious scam words. The baseline gets 10% label
accuracy on it. Every gold date is re-parsed by the real normalizer at generation time, so a
perfect extractor can always reach 100%. `synthetic_v1` stays as a regression set.

## 2026-12-17 — Phase 3: tracing via an allowlist, not a denylist
`agent/tracing.py` sends only the fields in `TRACE_FIELDS` (node, model, tokens, cost, latency,
prompt version, stop reason, fallback flag), plus the exception class name on failure. Input and
output are never passed to Langfuse, and a `mask` hook drops them anyway. Emails are grouped into
one trace per email using a truncated sha256 of the message id. Tracing is off unless both
Langfuse keys are set, and tests force it off (`HUNT_TRACING=off`).
Dependency: `langfuse` (official SDK, OTel-based). It's needed to export traces; there's no
lighter path that keeps cost and usage tracking in the Langfuse UI.

## 2026-12-17 — Phase 3: eval metric definitions
- Extraction accuracy is end to end: a misclassified job email counts as wrong for each field it
  lost. Both-empty counts as correct. Companies are compared after `normalize_key` (drops
  Pte/Ltd/Inc); roles are compared case- and whitespace-insensitively; datetimes as instants.
- Routing: positive = gold `expect_needs_review`; prediction = pipeline `needs_review`.
- Draft acceptance comes from production data, not the dataset: among decided `send_email`
  actions, the share executed at version 1 (sent without edits). Read with `--acceptance-db`.
- CI gate: `evals/results/baseline.json` keyed by `<run>@<dataset>[:limit]`. CI fails if any gated
  metric drops by more than `--max-drop` (default 0.02). The offline baseline gate always runs; a
  30-email live Haiku subset runs only when the repo has an `ANTHROPIC_API_KEY` secret.

## 2026-12-17 — Phase 4: demo isolation lives in the backend runtime
`api/runtime.py` decides the mode from `HUNT_MODE` at startup. Demo mode uses its own DB
(`DEMO_DATABASE_URL`, default local SQLite) and refuses to start if that URL is the personal
`DATABASE_URL`. It only builds the mock Gmail/Calendar, and it checks their types after start.
`require_personal_mode()` is the guard that every real Google backend (Phase 5) must call. The UI
has no say in any of this.

## 2026-12-17 — Phase 4: demo limits
- Rate limit: an in-memory sliding window per client IP on state-changing endpoints (fine for one
  instance; no Redis dependency). `HUNT_TRUST_PROXY=1` reads `X-Forwarded-For` behind Render or Fly.
- Spend cap: `SpendCappedLLM` checks the per-UTC-day `llm_spend` row before each call. Past the
  cap it switches to the free keyword baseline instead of failing. The demo defaults to the
  baseline; Claude is used only with `HUNT_DEMO_LLM=live` and a key.
- Personal mode for now uses a bearer token (`HUNT_API_TOKEN`). Phase 5 adds Google sign-in
  limited to the allowlist.

## 2026-12-17 — Phase 4: one container
FastAPI serves the built React app from `web/dist`, so there's one Docker image, one service and
no CORS. Dependencies: `fastapi[standard]` (stack-mandated; it brings uvicorn and httpx for
tests). The frontend uses React, Vite and TypeScript with no UI library or router: hash tabs and
plain CSS keep it small.

## 2026-12-17 — Export only our own spans to Langfuse
The Anthropic SDK (2.x) emits its own OpenTelemetry span per request (`anthropic.messages.create`).
Langfuse's exporter picked these up, adding Anthropic organization/workspace/request ids and a
second copy of each call's cost, which doubles cost totals. It had no message content in the first
live run, but it bypassed the `TRACE_FIELDS` allowlist. `LangfuseTracer` now passes
`should_export_span` so only spans from the `langfuse-sdk` scope are exported (verified live).

## 2026-12-17 — Phase 5: real Google in personal mode
- **Backends:** `mcp_server/google_backends.py` implements the existing Gmail/Calendar
  Protocols, so the graph, approvals and executor didn't change. Personal mode picks them
  automatically (`HUNT_BACKEND=mock` opts out). Their constructors and the token loader call
  `require_personal_mode()`, so demo mode can't build them or read the token.
- **Replies default to Gmail drafts** (`personal.reply_mode: draft`). The owner presses Send. Real
  sending is one setting away, and it still needs approval. Outgoing mail to recruiters is the one
  irreversible action, so drafts are the safer default until the agent has earned trust.
- **Idempotency:** Gmail doesn't de-duplicate on Message-ID, so before creating a draft or sending
  (and when reconciling) we search `rfc822msgid:` for the deterministic Message-ID. Calendar uses
  deterministic event ids, and a 409 on a duplicate counts as success. On writes, 5xx and network
  errors are treated as *uncertain* (reconcile first) and 429 as transient.
- **Threading:** the reply payload keeps only the Gmail id of the original email. The backend
  looks up its threadId, Message-ID and References at send time, so the approved payload stays
  small and hash-bound.
- **Auth:** OAuth Desktop-app flow with the four minimum scopes. The client file and refresh token
  live in `data/private/` (gitignored). Each load checks the account against
  `HUNT_ALLOWED_GOOGLE_ACCOUNTS`, and the app stays in Google's Testing status (test-user
  allowlist on Google's side). `google.oauth2`, `google_auth_oauthlib` and
  `google-api-python-client` are Google's official libraries.
- **Reading:** query `in:inbox newer_than:14d -category:promotions -category:social`, at most 20
  per sync, text/plain preferred, HTML converted with the stdlib parser, attachments never read,
  bodies truncated to 8000 chars. The agent never changes labels or read state.
- **Known limitation:** replies go to the `From` address. A `Reply-To` header is ignored for now,
  which matters for no-reply senders; draft mode lets the owner fix this before sending.

## 2026-12-17 — Phase 5 fixes found in live use
- **Listing vs. the per-sync cap:** the first live syncs listed only the newest 20 ids *before*
  deduplication, so once those were processed, older mail was never reached. Now all matches (up
  to 500) are listed oldest first, and the cap of 20 counts only new emails.
- **Flagged emails with nothing to approve now reach the queue.** A low-confidence "other", a
  suspected scam or a failed model call used to be flagged in the DB but produced no action, so it
  never appeared in the approval queue. They now create a `review_email` action. Executing it has
  no external side effect; it only records that a human looked. Chosen over a separate
  "review" list because the queue is the one place the owner already checks.
- **Draft signature:** drafts were signed with the demo persona even in personal mode. The real
  name now comes from `HUNT_CANDIDATE_NAME` in `.env`, is read only in personal mode, and never
  enters the repo or the public demo.
