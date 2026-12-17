## claude-sonnet-5-5 on `synthetic_hard_v1` (n=120)

- model: `anthropic:claude-sonnet-5-5`   git: `b48867b`   run: 2026-12-17T06:22:07+00:00

| metric | value |
|---|---|
| classification accuracy | 100.0% |
| extraction: company | 100.0% |
| extraction: role | 100.0% |
| extraction: deadline | 100.0% |
| extraction: interview_datetime | 100.0% |
| review routing precision | 100.0% |
| review routing recall | 100.0% |
| draft acceptance (prod audit log) | n/a |
| cost per email (USD) | 0.009003 |
| latency p50 / p95 (ms) | 4698.4 / 6974.1 |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | applied | online_assessment | interview | rejection | offer | other | error |
|---|---|---|---|---|---|---|---|
| applied | 25 | 0 | 0 | 0 | 0 | 0 | 0 |
| online_assessment | 0 | 20 | 0 | 0 | 0 | 0 | 0 |
| interview | 0 | 0 | 25 | 0 | 0 | 0 | 0 |
| rejection | 0 | 0 | 0 | 18 | 0 | 0 | 0 |
| offer | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 24 | 0 |

Label accuracy by edge case:

- lookalike_spam: 100.0% (n=8)
- portal_notification: 100.0% (n=5)
- timezone_ambiguous: 100.0% (n=5)
