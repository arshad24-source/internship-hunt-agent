"""Keyword/regex baseline used by `--fake-llm`. No model, no network, no cost.

It reads the same rendered prompts the real LLM gets, so the whole pipeline runs unchanged. It's
tuned to the synthetic templates and is NOT the agent: its job is to exercise the plumbing offline,
and to act as a non-LLM baseline in the Phase 3 eval comparison ("does the LLM beat regexes?").
"""

from __future__ import annotations

import re

from agent.llm import FakeLLM
from agent.prompt_loader import RenderedPrompt
from agent.schemas import Classification, Draft, Extraction, Label, Plan, ToolChoice

_SUBJECT_RE = re.compile(r"<subject>(.*?)</subject>", re.DOTALL)
_BODY_RE = re.compile(r"<body>\n(.*)\n</body>", re.DOTALL)

_TZ = r"(?: (?:SGT|JST|UTC\+8|UTC|\(GMT\+8\)))?"
_TIME = r"\d{1,2}:\d{2}(?: [AP]M)?"
_DATE_SPAN = (
    r"(?:(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day, )?"
    r"(?:\d{1,2} [A-Z][a-z]+ \d{4}(?:,? (?:at )?" + _TIME + r")?"
    r"|[A-Z][a-z]+ \d{1,2}, \d{4} at " + _TIME + r"|\d{4}-\d{2}-\d{2} \d{2}:\d{2}"
    r"|tomorrow at " + _TIME + r")" + _TZ
)
_SPAN_RE = re.compile(_DATE_SPAN)
_DEADLINE_RE = re.compile(r"(?:\bby|Due:) (" + _DATE_SPAN + r")")
_MEETING_LINK_RE = re.compile(r"https?://\S+/j/\d+")

_RULES: list[tuple[Label, tuple[str, ...]]] = [
    (Label.REJECTION, ("not selected", "unable to offer", "move forward with other candidates")),
    (Label.OFFER, ("pleased to offer", "offer of internship")),
    (
        Label.INTERVIEW,
        ("invite you to a", "interview is confirmed", "rescheduled", "interview for the"),
    ),  # fmt: skip
    (
        Label.ONLINE_ASSESSMENT,
        ("online assessment", "coding challenge", "assessment link", "task: online assessment"),
    ),  # fmt: skip
    (
        Label.APPLIED,
        ("application has been submitted", "received your application", "thank you for applying"),
    ),  # fmt: skip
]
_SCAM_SIGNS = ("gift card", "onboarding fee", "bank details", "nric")


def _email_parts(prompt: RenderedPrompt) -> tuple[str, str]:
    subject = _SUBJECT_RE.search(prompt.user)
    body = _BODY_RE.search(prompt.user)
    return (subject.group(1) if subject else ""), (body.group(1) if body else "")


def classify(prompt: RenderedPrompt) -> Classification:
    subject, body = _email_parts(prompt)
    text = f"{subject}\n{body}".lower()
    if any(sign in text for sign in _SCAM_SIGNS):
        return Classification(label=Label.OTHER, confidence=0.9, suspected_scam=True,
                              rationale="Scam keywords.")  # fmt: skip
    for label, phrases in _RULES:
        if any(p in text for p in phrases):
            return Classification(label=label, confidence=0.85, suspected_scam=False,
                                  rationale=f"Keyword match for {label.value}.")  # fmt: skip
    return Classification(label=Label.OTHER, confidence=0.8, suspected_scam=False,
                          rationale="No keyword matched.")  # fmt: skip


def _company(body: str) -> str | None:
    if m := re.search(r"^Company: (.+)$", body, re.MULTILINE):
        return m.group(1).strip()
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    # Signature lines look like "Talent Acquisition Partner, Acme Robotics".
    for line in reversed(lines):
        if m := re.fullmatch(r"[A-Za-z ]+, ([A-Z][\w&. ]+)", line):
            return m.group(1).strip()
    return None


def _role(subject: str, body: str) -> str | None:
    if m := re.search(r"^Position: (.+)$", body, re.MULTILINE):
        return m.group(1).strip()
    if m := re.search(r"\b((?:[A-Z][\w]* )+Intern)\b", f"{subject}\n{body}"):
        return m.group(1).strip()
    return None


def extract(prompt: RenderedPrompt) -> Extraction:
    subject, body = _email_parts(prompt)
    # Ignore forwarded-header lines ("Date: ...") when looking for event dates.
    content = "\n".join(ln for ln in body.splitlines() if not ln.startswith("Date: "))
    is_interview = "classified as: interview" in prompt.user
    spans = _SPAN_RE.findall(content)
    deadline = _DEADLINE_RE.search(content)
    link = _MEETING_LINK_RE.search(content)
    return Extraction(
        company=_company(body),
        role=_role(subject, body),
        deadline_text=deadline.group(1) if deadline and not is_interview else None,
        interview_datetime_text=spans[-1] if is_interview and spans else None,  # last = new slot
        interview_link=link.group(0) if is_interview and link else None,
    )


def draft(prompt: RenderedPrompt) -> Draft:
    subject, _ = _email_parts(prompt)
    name = re.search(r"Sign off as (.+?)\.$", prompt.system, re.MULTILINE)
    signer = name.group(1) if name else "Candidate"
    kind = re.search(r"^Draft kind: (\w+)", prompt.user, re.MULTILINE)
    bodies = {
        "follow_up": "Thank you for confirming my application. I remain very interested in the "
        "role.",
        "acknowledge": "Thank you for the invitation. I'll complete the assessment before the "
        "deadline.",
        "confirm_interview": "Thank you for the invitation. I confirm I'm available at the "
        "proposed time.",
        "thank_you": "Thank you very much for the offer. I'm reviewing it and will respond "
        "before the deadline.",
    }
    text = bodies.get(kind.group(1) if kind else "", "Thank you for your email.")
    clean_subject = re.sub(r"^(?:Fwd|Re): ", "", subject)
    return Draft(
        subject=f"Re: {clean_subject}", body=f"Hello,\n\n{text}\n\nBest regards,\n{signer}"
    )


def plan(prompt: RenderedPrompt) -> Plan:
    """Use every allowed tool except clarification; events only when a date was verified."""
    allowed = re.search(r"^Tools you may choose from: (.*)$", prompt.user, re.MULTILINE)
    names = [t.strip() for t in allowed.group(1).split(",")] if allowed else []
    has_date = any(
        not re.search(rf"^- {field}: unknown$", prompt.user, re.MULTILINE)
        for field in ("Interview date/time", "Deadline")
    )
    skip = {ToolChoice.REQUEST_CLARIFICATION} | (set() if has_date else {ToolChoice.PROPOSE_EVENT})
    tools = [ToolChoice(n) for n in names if n and n not in skip]
    return Plan(tools=tools, reason="Baseline: all allowed tools.")


def baseline_llm() -> FakeLLM:
    return FakeLLM({"classify": classify, "extract": extract, "plan": plan, "draft": draft})
