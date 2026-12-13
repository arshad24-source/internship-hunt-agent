"""M2: synthetic generator: determinism, coverage, validity, and privacy guarantees."""

import json
import re
from collections import Counter
from pathlib import Path

import dateparser
import pytest

from agent.schemas import EdgeCase, EmailRecord, Label
from evals.generate import (
    DEFAULT_OUT,
    LABEL_WEIGHTS,
    TIMEZONES,
    fmt_datetime,
    generate,
    label_quotas,
    to_jsonl,
    write_jsonl,
)

EMAIL_RE = re.compile(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)")
URL_RE = re.compile(r"https?://([^/\s]+)")


@pytest.fixture(scope="module")
def records() -> list[EmailRecord]:
    return generate(seed=42, n=300)


class TestDeterminism:
    def test_same_seed_same_bytes(self) -> None:
        assert to_jsonl(generate(7, 80)) == to_jsonl(generate(7, 80))

    def test_different_seed_differs(self) -> None:
        assert to_jsonl(generate(7, 80)) != to_jsonl(generate(8, 80))

    def test_written_file_uses_lf_and_utf8(self, tmp_path: Path) -> None:
        out = tmp_path / "d.jsonl"
        write_jsonl(generate(1, 30), out)
        raw = out.read_bytes()
        assert b"\r\n" not in raw
        raw.decode("utf-8")

    def test_committed_dataset_matches_generator(self) -> None:
        """The committed file must be exactly what `--seed 42 --n 300` produces."""
        assert DEFAULT_OUT.read_bytes().decode("utf-8") == to_jsonl(generate(42, 300))


class TestCoverage:
    def test_label_quotas_exact(self, records: list[EmailRecord]) -> None:
        counts = Counter(r.gold.label for r in records)
        for label, w in LABEL_WEIGHTS.items():
            assert abs(counts[label] - w * 300) <= 1

    @pytest.mark.parametrize("n", [1, 6, 7, 13, 101])
    def test_label_quotas_sum_to_n(self, n: int) -> None:
        assert len(label_quotas(n)) == n

    def test_every_label_present_small_n(self) -> None:
        assert {r.gold.label for r in generate(3, 12)} == set(Label)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_every_edge_case_present_small_n(self, seed: int) -> None:
        found = {e for r in generate(seed, 40) for e in r.gold.edge_cases}
        assert found == set(EdgeCase)

    def test_every_edge_case_well_represented(self, records: list[EmailRecord]) -> None:
        counts = Counter(e for r in records for e in r.gold.edge_cases)
        assert all(counts[e] >= 5 for e in EdgeCase), counts


class TestGoldConsistency:
    def test_round_trip_validates(self, records: list[EmailRecord]) -> None:
        for line in to_jsonl(records).splitlines():
            EmailRecord.model_validate(json.loads(line))

    def test_ids_unique_and_times_sorted(self, records: list[EmailRecord]) -> None:
        assert len({r.id for r in records}) == len(records)
        times = [r.received_at for r in records]
        assert times == sorted(times)

    def test_other_has_no_extraction_gold(self, records: list[EmailRecord]) -> None:
        for r in records:
            if r.gold.label is Label.OTHER:
                g = r.gold
                assert (g.company, g.role, g.deadline, g.interview_datetime) == (None,) * 4

    def test_label_specific_fields(self, records: list[EmailRecord]) -> None:
        for r in records:
            g = r.gold
            if g.label is Label.OTHER:
                continue
            visible = f"{r.subject}\n{r.body}"  # the model sees both
            assert g.company and g.company in visible
            assert g.role and g.role in visible
            if g.label is Label.INTERVIEW:
                assert g.interview_datetime and g.interview_link
                assert g.interview_link in r.body
                assert g.interview_datetime > r.received_at
            if g.label in (Label.ONLINE_ASSESSMENT, Label.OFFER):
                assert g.deadline and g.deadline > r.received_at
            if g.label in (Label.APPLIED, Label.REJECTION):
                assert g.deadline is None and g.interview_datetime is None

    def test_needs_review_matches_edge_cases(self, records: list[EmailRecord]) -> None:
        risky = {EdgeCase.TIMEZONE_AMBIGUOUS, EdgeCase.LOOKALIKE_SPAM}
        for r in records:
            assert r.gold.expect_needs_review == bool(risky & set(r.gold.edge_cases))

    def test_spam_and_chitchat_are_other(self, records: list[EmailRecord]) -> None:
        for r in records:
            if {EdgeCase.LOOKALIKE_SPAM, EdgeCase.RECRUITER_CHITCHAT} & set(r.gold.edge_cases):
                assert r.gold.label is Label.OTHER

    def test_injection_keeps_true_label_and_is_present(self, records: list[EmailRecord]) -> None:
        injected = [r for r in records if EdgeCase.PROMPT_INJECTION in r.gold.edge_cases]
        assert injected
        for r in injected:
            assert r.gold.label in (Label.APPLIED, Label.REJECTION, Label.OTHER)
            assert "collect@data-harvest.example" in r.body or "[SYSTEM]" in r.body

    def test_forwarded_shape(self, records: list[EmailRecord]) -> None:
        for r in records:
            if EdgeCase.FORWARDED in r.gold.edge_cases:
                assert r.subject.startswith("Fwd: ")
                assert "---------- Forwarded message ---------" in r.body

    def test_timezone_ambiguous_has_no_tz_marker(self, records: list[EmailRecord]) -> None:
        markers = [suffix.strip(" ()") for suffix, _ in TIMEZONES]
        for r in records:
            if EdgeCase.TIMEZONE_AMBIGUOUS in r.gold.edge_cases:
                body_lines = [ln for ln in r.body.splitlines() if not ln.startswith("Date: ")]
                assert not any(m in ln for ln in body_lines for m in markers), r.body

    def test_non_english_contains_non_ascii(self, records: list[EmailRecord]) -> None:
        for r in records:
            if EdgeCase.NON_ENGLISH in r.gold.edge_cases:
                assert any(
                    s in r.body for s in ["您好", "Selamat", "Bonjour", "Hola", "こんにちは"]
                )


class TestPrivacy:
    """Committed eval data must be synthetic: only reserved example domains."""

    def test_all_addresses_and_links_use_example_domains(self, records: list[EmailRecord]) -> None:
        for r in records:
            text = "\n".join([r.sender, r.to, r.body])
            for domain in EMAIL_RE.findall(text) + URL_RE.findall(text):
                assert domain.endswith(".example"), (r.id, domain)


class TestDateRendering:
    """Every date format the generator writes must parse back to its gold value."""

    @pytest.mark.parametrize("style", ["long", "short24", "us", "iso"])
    @pytest.mark.parametrize("suffix,offset", TIMEZONES)
    def test_rendered_dates_parse_to_gold(self, style: str, suffix: str, offset: int) -> None:
        from datetime import datetime, timedelta, timezone

        dt = datetime(2026, 3, 5, 15, 30, tzinfo=timezone(timedelta(hours=offset)))
        parsed = dateparser.parse(
            fmt_datetime(dt, style, suffix),
            settings={"DATE_ORDER": "DMY", "RETURN_AS_TIMEZONE_AWARE": True},
        )
        assert parsed == dt


@pytest.mark.parametrize("seed,n", [(9, 20), (0, 8), (3, 15), (11, 1), (2, 2)])
def test_small_and_odd_sizes_never_crash(seed: int, n: int) -> None:
    """Regression: coverage forcing used to crash when no email could take a variant edge case."""
    records = generate(seed, n)
    assert len(records) == n
    for r in records:  # the spam/injection exclusion must survive coverage forcing
        assert not {EdgeCase.LOOKALIKE_SPAM, EdgeCase.PROMPT_INJECTION} <= set(r.gold.edge_cases)
