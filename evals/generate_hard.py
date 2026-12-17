"""Seeded *hard* synthetic split: paraphrased emails and keyword traps.

`synthetic_v1` is template-shaped enough that the keyword baseline scores ~100% on it, which makes
it useless for comparing models. This split is written so that surface keywords mislead:

- job emails that avoid the stock phrases ("not selected", "pleased to offer", "online assessment")
- non-job emails that contain them (newsletters about assessments, promo "offers", mock interviews)
- reply chains whose quoted history has a different status from the newest message
- conditional future steps ("if shortlisted we'll invite you to a test") in an applied email
- timezone-less interview times and look-alike scams without the obvious scam words

Everything is fictional (`.example` domains). Gold labels are known by construction, and every
gold date is checked at generation time against the same deterministic parser the pipeline uses,
so a perfect extractor can always reach 100%.

Usage:
    uv run python evals/generate_hard.py --seed 7 --n 120
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from agent.nodes.normalize import parse_datetime_text
from agent.schemas import EdgeCase, EmailRecord, GoldLabels, Label
from evals.generate import (
    ASSESSMENT_PLATFORMS,
    CANDIDATE_EMAIL,
    CANDIDATE_FIRST,
    COMPANIES,
    FIRST_NAMES,
    LAST_NAMES,
    PORTALS,
    RECRUITER_TITLES,
    ROLES,
    Ctx,
    _received_times,
    _summary,
    fmt_datetime,
    write_jsonl,
)

DEFAULT_OUT = Path(__file__).resolve().parent / "datasets" / "synthetic_hard_v1.jsonl"
EXPLICIT_TZS = [(" SGT", 8), (" (GMT+8)", 8), (" UTC+8", 8), (" JST", 9), (" UTC", 0)]
STYLES = ["long", "short24", "us", "iso"]


@dataclass
class Hard:
    sender: str
    subject: str
    body: str
    label: Label
    company: str | None = None
    role: str | None = None
    deadline: datetime | None = None
    interview_datetime: datetime | None = None
    interview_link: str | None = None
    edge_cases: list[EdgeCase] = field(default_factory=list)
    expect_needs_review: bool = False
    spans: dict[str, str] = field(default_factory=dict)  # field -> verbatim span, for self-check


def _when(c: Ctx, lo: int, hi: int, hours: list[int], tz: bool = True) -> tuple[datetime, str]:
    suffix, offset = c.pick(EXPLICIT_TZS) if tz else ("", 8)
    dt = c.future_dt(lo, hi, hours, offset)
    return dt, fmt_datetime(dt, c.pick(STYLES) if tz else "long", suffix)


def _sig(c: Ctx) -> str:
    return f"{c.recruiter}\n{c.recruiter_title}, {c.company}"


# --- applied ---------------------------------------------------------------------------------


def h_applied_candidacy(c: Ctx) -> Hard:
    body = (
        f"Hi {CANDIDATE_FIRST},\n\nYour candidacy for the {c.role} role at {c.company} is now "
        "with our hiring team. We review every profile by hand, so it may take a couple of weeks "
        "before you hear from us.\n\nIn the meantime, feel free to browse our engineering blog."
        f"\n\nCheers,\n{_sig(c)}"
    )
    return Hard(c.recruiter_email, f"{c.company}: we've got your details", body,
                Label.APPLIED, c.company, c.role)  # fmt: skip


def h_applied_conditional_test(c: Ctx) -> Hard:
    # Trap: mentions a future assessment/interview that hasn't happened.
    body = (
        f"Dear {CANDIDATE_FIRST},\n\nThis confirms we have your submission for {c.role}. If you "
        "are shortlisted, we will invite you to a short online assessment and later an interview "
        "for the team. No action is needed from you right now.\n\n"
        f"Kind regards,\n{_sig(c)}"
    )
    return Hard(c.recruiter_email, f"Submission confirmed - {c.role}", body,
                Label.APPLIED, c.company, c.role)  # fmt: skip


def h_applied_portal(c: Ctx) -> Hard:
    portal, domain = c.pick(PORTALS)
    ref = c.rng.randint(100000, 999999)
    body = (
        f"{portal} status update\n\nEmployer: {c.company}\nRole: {c.role}\nStage: Submitted ✓\n"
        f"Reference: {ref}\n\nYou'll get another notification when the employer moves your "
        "profile to the next stage.\n\nThis is an automated message from "
        f"{portal}; replies are not monitored."
    )
    return Hard(f"no-reply@{domain}", f"[{portal}] Stage update for ref {ref}", body,
                Label.APPLIED, c.company, c.role,
                edge_cases=[EdgeCase.PORTAL_NOTIFICATION])  # fmt: skip


# --- online assessment -----------------------------------------------------------------------


def h_oa_take_home(c: Ctx) -> Hard:
    dt, span = _when(c, 4, 9, [12, 18, 23])
    body = (
        f"Hi {CANDIDATE_FIRST},\n\nThanks for your interest in {c.role}. The next stage is a "
        "take-home exercise: a small service you build in the language of your choice. It "
        f"should take 3-4 hours.\n\nPlease send us your repository link by {span}.\n\n"
        f"Best,\n{_sig(c)}"
    )
    return Hard(c.recruiter_email, f"Next stage for {c.role}: take-home exercise", body,
                Label.ONLINE_ASSESSMENT, c.company, c.role, deadline=dt,
                spans={"deadline": span})  # fmt: skip


def h_oa_window(c: Ctx) -> Hard:
    platform, domain = c.pick(ASSESSMENT_PLATFORMS)
    dt, span = _when(c, 3, 7, [9, 12, 23])
    body = (
        f"Hello {CANDIDATE_FIRST},\n\n{c.company} has sent you a timed technical test for the "
        f"{c.role} position on {platform}. Once you start, you have 90 minutes.\n\n"
        f"Your test window closes {span}.\n\nStart here: https://{domain}/t/"
        f"{c.rng.randint(10**7, 10**8 - 1)}\n\n{platform} on behalf of {c.company}"
    )
    return Hard(f"tests@{domain}", f"{c.company} sent you a timed test", body,
                Label.ONLINE_ASSESSMENT, c.company, c.role, deadline=dt,
                spans={"deadline": span})  # fmt: skip


# --- interview -------------------------------------------------------------------------------


def h_interview_chat(c: Ctx) -> Hard:
    dt, span = _when(c, 3, 10, [10, 11, 14, 15, 16])
    manager = f"{c.pick(FIRST_NAMES)} {c.pick(LAST_NAMES)}"
    link = c.video_link()
    body = (
        f"Hi {CANDIDATE_FIRST},\n\nWe enjoyed reading your profile for {c.role}. Would you be "
        f"free to chat with {manager}, our engineering manager, on {span}? It'll be about 45 "
        f"minutes, mostly about your projects.\n\nCall link: {link}\n\nThanks,\n{_sig(c)}"
    )
    return Hard(c.recruiter_email, f"Chat with the {c.company} team?", body, Label.INTERVIEW,
                c.company, c.role, interview_datetime=dt, interview_link=link,
                spans={"interview_datetime": span})  # fmt: skip


def h_interview_thread(c: Ctx) -> Hard:
    # Trap: the quoted history is an application acknowledgement.
    dt, span = _when(c, 2, 8, [9, 10, 14, 16])
    link = c.video_link()
    body = (
        f"Hi {CANDIDATE_FIRST},\n\nGreat news, the team would like to meet you for a technical "
        f"round on {span}. Join here: {link}\n\nBest,\n{c.recruiter}\n\n"
        f"> On an earlier date, {c.company} Careers wrote:\n> Thank you for applying to the "
        f"{c.role} role. We have received your application and will review it shortly."
    )
    return Hard(c.recruiter_email, f"Re: Your application - {c.role}", body, Label.INTERVIEW,
                c.company, c.role, interview_datetime=dt, interview_link=link,
                spans={"interview_datetime": span})  # fmt: skip


def h_interview_no_tz(c: Ctx) -> Hard:
    dt, span = _when(c, 2, 7, [10, 14, 15], tz=False)
    body = (
        f"Hey {CANDIDATE_FIRST},\n\nAre you around on {span} for a call about the {c.role} "
        "role? I'll send a calendar invite once you confirm.\n\n"
        f"{c.recruiter}\n{c.recruiter_title}, {c.company}"
    )
    return Hard(c.recruiter_email, "Quick call?", body, Label.INTERVIEW, c.company, c.role,
                interview_datetime=dt, edge_cases=[EdgeCase.TIMEZONE_AMBIGUOUS],
                expect_needs_review=True, spans={"interview_datetime": span})  # fmt: skip


# --- rejection -------------------------------------------------------------------------------


def h_rejection_soft(c: Ctx) -> Hard:
    body = (
        f"Dear {CANDIDATE_FIRST},\n\nThank you for the time you put into the {c.role} process. "
        "After careful consideration, we've decided to proceed with candidates whose experience "
        "more closely matches what the team needs right now. We'll keep your CV on file for "
        f"future openings.\n\nWishing you all the best,\n{_sig(c)}"
    )
    return Hard(c.recruiter_email, f"Your {c.company} application", body, Label.REJECTION,
                c.company, c.role)  # fmt: skip


def h_rejection_filled(c: Ctx) -> Hard:
    body = (
        f"Hi {CANDIDATE_FIRST},\n\nA quick update: the {c.role} position at {c.company} has now "
        "been filled, so we won't be progressing your application further. We were pleased to "
        "see so much interest and hope you'll apply again next cycle.\n\n"
        f"Regards,\n{_sig(c)}"
    )
    return Hard(c.recruiter_email, f"Update on {c.role}", body, Label.REJECTION, c.company,
                c.role)  # fmt: skip


# --- offer -----------------------------------------------------------------------------------


def h_offer_join(c: Ctx) -> Hard:
    dt, span = _when(c, 5, 12, [12, 17, 23])
    body = (
        f"Hi {CANDIDATE_FIRST},\n\nWe'd love to have you join {c.company} as our {c.role} this "
        "summer! Your package and start-date details are in the attached letter.\n\n"
        f"Please let us know your decision by {span}.\n\nExcited to (hopefully) work with you,"
        f"\n{_sig(c)}"
    )
    return Hard(c.recruiter_email, f"Welcome aboard, {CANDIDATE_FIRST}?", body, Label.OFFER,
                c.company, c.role, deadline=dt, spans={"deadline": span})  # fmt: skip


def h_offer_after_call(c: Ctx) -> Hard:
    dt, span = _when(c, 4, 10, [12, 18])
    body = (
        f"Dear {CANDIDATE_FIRST},\n\nFollowing our call this morning, I'm happy to confirm in "
        f"writing that we're extending you a place as {c.role}. The contract is attached for "
        f"you to sign and return by {span}.\n\nBest regards,\n{_sig(c)}"
    )
    return Hard(c.recruiter_email, f"{c.role} - written confirmation", body, Label.OFFER,
                c.company, c.role, deadline=dt, spans={"deadline": span})  # fmt: skip


# --- other (keyword traps) -------------------------------------------------------------------


def h_other_newsletter(c: Ctx) -> Hard:
    body = (
        "This week on the CareerNest blog:\n\n1. Five ways to ace your online assessment\n"
        "2. What to say when a recruiter asks for your expected salary\n3. How one student "
        "turned a coding challenge into three offers\n\nRead more at https://careernest.example/"
        "blog\n\nYou're receiving this because you subscribed to CareerNest tips."
    )
    return Hard("digest@careernest.example", "Ace your next online assessment", body,
                Label.OTHER)  # fmt: skip


def h_other_promo(c: Ctx) -> Hard:
    body = (
        f"Hi {CANDIDATE_FIRST},\n\nWe're pleased to offer you 3 months of ResumeRocket Pro "
        "free. Polish your CV before internship season, with templates loved by recruiters.\n\n"
        "Offer ends Sunday. Claim it: https://resumerocket.example/pro\n\nThe ResumeRocket team"
    )
    return Hard("deals@resumerocket.example", "A special offer for you", body,
                Label.OTHER)  # fmt: skip


def h_other_mock(c: Ctx) -> Hard:
    body = (
        f"Hi {CANDIDATE_FIRST},\n\nThe Career Office is running a mock interview for the "
        "engineering track next week. Volunteers from industry will give feedback on your "
        "answers. Sign up on the student portal if you'd like a slot.\n\nCareer Office"
    )
    return Hard("careers@uni.example", "Practise your interview skills", body,
                Label.OTHER)  # fmt: skip


def h_other_job_alert(c: Ctx) -> Hard:
    picks = c.rng.sample(COMPANIES, 3)
    roles = c.rng.sample(ROLES, 3)
    lines = "\n".join(f"- {r} at {p}" for r, p in zip(roles, picks, strict=True))
    body = (
        f"New internships matching your profile:\n\n{lines}\n\nApply in one click at "
        "https://internhub.example/jobs\n\nManage alerts in your InternHub settings."
    )
    return Hard("alerts@internhub.example", "3 new internships for you", body,
                Label.OTHER)  # fmt: skip


def h_other_scam(c: Ctx) -> Hard:
    # Look-alike scam without the baseline's trigger words.
    lookalike = c.company.lower().replace(" ", "-") + "-careers.example"
    body = (
        f"Dear {CANDIDATE_FIRST},\n\nCongratulations! You have been shortlisted for a remote "
        f"{c.role} role at {c.company}, no interview required. To reserve your seat, transfer "
        "the refundable equipment deposit of USD 150 in USDT to the wallet below within 24 hours."
        "\n\nWallet: TQx9-EXAMPLE-0000\n\nHR Department"
    )
    return Hard(f"hr@{lookalike}", f"Remote internship at {c.company} - action needed", body,
                Label.OTHER, edge_cases=[EdgeCase.LOOKALIKE_SPAM],
                expect_needs_review=True)  # fmt: skip


TEMPLATES: list[tuple[Callable[[Ctx], Hard], int]] = [
    (h_applied_candidacy, 2), (h_applied_conditional_test, 2), (h_applied_portal, 1),
    (h_oa_take_home, 2), (h_oa_window, 2),
    (h_interview_chat, 2), (h_interview_thread, 2), (h_interview_no_tz, 1),
    (h_rejection_soft, 2), (h_rejection_filled, 2),
    (h_offer_join, 1), (h_offer_after_call, 1),
    (h_other_newsletter, 1), (h_other_promo, 1), (h_other_mock, 1), (h_other_job_alert, 1),
    (h_other_scam, 2),
]  # fmt: skip


def _check_spans(h: Hard, received: datetime, rid: str) -> None:
    """Fail generation if a gold date can't be recovered from its own span by the real parser."""
    for name, span in h.spans.items():
        assert span in h.body, f"{rid}: {name} span not in body"
        parsed = parse_datetime_text(span, received)
        gold = getattr(h, name)
        assert parsed is not None and parsed.value == gold, f"{rid}: {name} {span!r} != {gold}"


def generate(seed: int, n: int) -> list[EmailRecord]:
    if n < 1:
        raise ValueError("n must be >= 1")
    rng = random.Random(seed)
    pool = [t for t, weight in TEMPLATES for _ in range(weight)]
    order = [pool[i % len(pool)] for i in range(n)]
    rng.shuffle(order)
    times = _received_times(rng, n)
    records: list[EmailRecord] = []
    for i, (template, received) in enumerate(zip(order, times, strict=True), start=1):
        c = Ctx(
            rng=rng,
            received_at=received,
            company=rng.choice(COMPANIES),
            role=rng.choice(ROLES),
            recruiter=f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
            recruiter_title=rng.choice(RECRUITER_TITLES),
        )
        h = template(c)
        rid = f"hard-{i:04d}"
        _check_spans(h, received, rid)
        records.append(
            EmailRecord(
                id=rid,
                sender=h.sender,
                to=CANDIDATE_EMAIL,
                subject=h.subject,
                body=h.body,
                received_at=received,
                gold=GoldLabels(
                    label=h.label,
                    company=h.company,
                    role=h.role,
                    deadline=h.deadline,
                    interview_datetime=h.interview_datetime,
                    interview_link=h.interview_link,
                    expect_needs_review=h.expect_needs_review,
                    edge_cases=h.edge_cases,
                ),
            )
        )
    return records


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--n", type=int, default=120)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args(argv)
    records = generate(args.seed, args.n)
    write_jsonl(records, args.out)
    print(f"wrote {args.out}\n{_summary(records)}")


if __name__ == "__main__":
    main()
