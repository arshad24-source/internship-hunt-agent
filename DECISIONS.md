# Decisions

Design decisions that weren't obvious, with the option chosen and why.

## 2026-12-13 — Default LLM provider: Anthropic
Phase 1 defaults to Anthropic (Haiku for classify/extract, Sonnet for draft). Model names live in
`config/settings.yaml` as `"<provider>:<model>"`, so a second provider for the Phase 3 comparison is
one extra integration package plus a config change.

## 2026-12-13 — Own provider map instead of `langchain.init_chat_model`
`init_chat_model` lives in the full `langchain` package, which we don't otherwise need. `agent/llm.py`
has a small map from provider prefix to LangChain chat-model class (currently only `anthropic`).
It still returns LangChain chat models, so `.with_structured_output()` and the Langfuse LangChain
callback (Phase 3) work unchanged.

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
