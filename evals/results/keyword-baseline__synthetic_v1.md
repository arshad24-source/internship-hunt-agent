## keyword-baseline on `synthetic_v1` (n=300)

- model: `none (regex)`   git: `5e03688`   run: 2026-12-17T05:55:16+00:00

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
| cost per email (USD) | 0.0 |
| latency p50 / p95 (ms) | 1.6 / 7.2 |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | applied | online_assessment | interview | rejection | offer | other | error |
|---|---|---|---|---|---|---|---|
| applied | 66 | 0 | 0 | 0 | 0 | 0 | 0 |
| online_assessment | 0 | 48 | 0 | 0 | 0 | 0 | 0 |
| interview | 0 | 0 | 54 | 0 | 0 | 0 | 0 |
| rejection | 0 | 0 | 0 | 48 | 0 | 0 | 0 |
| offer | 0 | 0 | 0 | 0 | 24 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 60 | 0 |

Label accuracy by edge case:

- forwarded: 100.0% (n=19)
- lookalike_spam: 100.0% (n=17)
- multiple_dates: 100.0% (n=30)
- non_english: 100.0% (n=24)
- portal_notification: 100.0% (n=31)
- prompt_injection: 100.0% (n=15)
- recruiter_chitchat: 100.0% (n=13)
- timezone_ambiguous: 100.0% (n=13)
