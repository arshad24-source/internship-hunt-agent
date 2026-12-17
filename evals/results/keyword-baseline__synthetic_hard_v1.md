## keyword-baseline on `synthetic_hard_v1` (n=120)

- model: `none (regex)`   git: `a3196e2`   run: 2026-12-17T06:06:05+00:00

| metric | value |
|---|---|
| classification accuracy | 10.0% |
| extraction: company | 10.4% |
| extraction: role | 20.8% |
| extraction: deadline | 70.8% |
| extraction: interview_datetime | 74.0% |
| review routing precision | 0.0% |
| review routing recall | 0.0% |
| draft acceptance (prod audit log) | n/a |
| cost per email (USD) | 0.0 |
| latency p50 / p95 (ms) | 0.7 / 1.7 |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | applied | online_assessment | interview | rejection | offer | other | error |
|---|---|---|---|---|---|---|---|
| applied | 0 | 0 | 10 | 0 | 0 | 15 | 0 |
| online_assessment | 0 | 0 | 0 | 0 | 0 | 20 | 0 |
| interview | 10 | 0 | 0 | 0 | 0 | 15 | 0 |
| rejection | 0 | 0 | 0 | 0 | 0 | 18 | 0 |
| offer | 0 | 0 | 0 | 0 | 0 | 8 | 0 |
| other | 0 | 4 | 4 | 0 | 4 | 12 | 0 |

Label accuracy by edge case:

- lookalike_spam: 100.0% (n=8)
- portal_notification: 0.0% (n=5)
- timezone_ambiguous: 0.0% (n=5)
