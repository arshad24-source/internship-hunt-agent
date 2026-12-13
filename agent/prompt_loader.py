"""Load versioned prompt templates from agent/prompts/ and render emails safely into them.

Prompt file format:
    <!-- version: N -->
    ## system
    ...
    ## user
    ... $email ...

Templates use `string.Template` ($name placeholders). Values are inserted verbatim and never
re-parsed, so `$` or `{}` inside an email can't inject template variables. A literal `$` in the
template text itself must be written as `$$`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from string import Template

from agent.config import NodeName
from agent.schemas import EmailRecord

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

_VERSION_RE = re.compile(r"^<!--\s*version:\s*(\d+)\s*-->\s*$", re.MULTILINE)
_SECTION_RE = re.compile(r"^## (system|user)\s*$", re.MULTILINE)

# Tag names used inside the <email> wrapper. Any of these appearing in untrusted content is
# neutralised so the content can't close the wrapper early and pose as instructions.
_EMAIL_TAGS = ("email", "from", "subject", "received_at", "body")
_TAG_RE = re.compile(rf"<(/?\s*(?:{'|'.join(_EMAIL_TAGS)})\b)", re.IGNORECASE)


@dataclass(frozen=True)
class RenderedPrompt:
    node: NodeName
    version: int
    system: str
    user: str


@dataclass(frozen=True)
class PromptTemplate:
    node: NodeName
    version: int
    system: Template
    user: Template

    def render(self, **values: str) -> RenderedPrompt:
        """Fill placeholders. Raises KeyError if the template needs a value that wasn't given."""
        return RenderedPrompt(
            node=self.node,
            version=self.version,
            system=self.system.substitute(values),
            user=self.user.substitute(values),
        )


def parse_prompt(node: NodeName, text: str) -> PromptTemplate:
    version_match = _VERSION_RE.search(text)
    if not version_match:
        raise ValueError(f"prompt {node!r} is missing a '<!-- version: N -->' header")
    parts = _SECTION_RE.split(text)
    # split() gives: [preamble, "system", body, "user", body]
    sections = dict(zip(parts[1::2], (p.strip() for p in parts[2::2]), strict=True))
    if list(sections) != ["system", "user"]:
        raise ValueError(f"prompt {node!r} must have '## system' then '## user' sections")
    return PromptTemplate(
        node=node,
        version=int(version_match.group(1)),
        system=Template(sections["system"]),
        user=Template(sections["user"]),
    )


@cache
def load_prompt(node: NodeName) -> PromptTemplate:
    return parse_prompt(node, (PROMPTS_DIR / f"{node}.md").read_text(encoding="utf-8"))


def _neutralise(text: str) -> str:
    return _TAG_RE.sub(r"&lt;\1", text)


def render_email(email: EmailRecord) -> str:
    """Wrap an email in delimiter tags for the prompt. Gold labels are never included."""
    return (
        "<email>\n"
        f"<from>{_neutralise(email.sender)}</from>\n"
        f"<subject>{_neutralise(email.subject)}</subject>\n"
        f"<received_at>{email.received_at.isoformat()}</received_at>\n"
        f"<body>\n{_neutralise(email.body)}\n</body>\n"
        "</email>"
    )
