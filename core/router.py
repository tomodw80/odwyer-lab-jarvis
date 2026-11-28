"""The router: picks which brain answers, and refuses when a law says no.

Order of decisions for every request:
  1. The request's privacy tag must be public, personal or work.
  2. Tom's explicit choice ("use the smart brain", or --brain) wins; otherwise the boot brain.
  3. Privacy (law 8): work never leaves the machine; a brain only sees tags in its allowed_tags;
     personal goes to a cloud brain only if privacy.personal_allowed_cloud_brains names it.
  4. A brain whose model wasn't on the live list is unavailable, never swapped (law 3).
  5. Spend: past monthly_spend_limit_eur, cloud is refused and the local brain answers.
The model never sees or influences any of this.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from core.brains import TAGS, Brain, BrainError, LiveStatus, Receipt, Shelf, load_persona, send
from core.meter import Meter, MeterError

_CHOICE = re.compile(r"\buse (?:the )?([a-z][\w ]*?) brain\b", re.IGNORECASE)


@dataclass
class Route:
    brain: Brain | None
    refusal: str | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class Answer:
    receipt: Receipt | None
    refusal: str | None = None
    notes: list[str] = field(default_factory=list)


def parse_choice(text: str) -> str | None:
    """Pull an explicit brain request out of Tom's words, e.g. 'use the smart brain'."""
    m = _CHOICE.search(text or "")
    return m.group(1).strip() if m else None


class Router:
    def __init__(self, shelf: Shelf, statuses: dict[str, LiveStatus], meter: Meter, sender=send):
        self.shelf = shelf
        self.statuses = statuses
        self.meter = meter
        self.sender = sender

    # -- rules ---------------------------------------------------------

    def _privacy_refusal(self, brain: Brain, tag: str) -> str | None:
        if tag == "work" and not brain.is_local:
            return f"Refused: work content never leaves this machine, so {brain.name} can't have it (law 8)."
        if tag not in brain.allowed_tags:
            return (
                f"Refused: {brain.name} isn't allowed {tag} content "
                f"(its allowed_tags are {', '.join(sorted(brain.allowed_tags))}; law 8)."
            )
        if tag == "personal" and not brain.is_local and brain.name not in self.shelf.personal_allowed_cloud:
            return (
                f"Refused: personal content only goes to a cloud brain named in "
                f"privacy.personal_allowed_cloud_brains, and {brain.name} isn't (law 8)."
            )
        return None

    def _availability_refusal(self, brain: Brain) -> str | None:
        status = self.statuses.get(brain.name)
        if status is None:
            return f"Refused: {brain.name} hasn't been checked against its live model list (law 3)."
        if not status.ok:
            return f"Refused: {brain.name} is unavailable: {status.reason}"
        return None

    def route(self, tag: str, text: str = "", explicit: str | None = None) -> Route:
        if tag not in TAGS:
            raise ValueError(f"privacy tag must be one of {', '.join(TAGS)}, got {tag!r}")

        wanted = explicit or parse_choice(text)
        if wanted:
            brain = self.shelf.get(wanted) or self.shelf.find(wanted)
            if brain is None:
                return Route(None, f"Refused: there's no brain called '{wanted}' on the shelf.")
        else:
            brain = self.shelf.boot

        refusal = self._privacy_refusal(brain, tag) or self._availability_refusal(brain)
        if refusal:
            return Route(None, refusal)

        notes = []
        if not brain.is_local:
            try:
                over = self.meter.over_limit()
                reason = (
                    f"monthly spend EUR {self.meter.spent():.2f} has reached the "
                    f"EUR {self.meter.limit_eur:.2f} limit"
                )
            except MeterError as exc:
                over, reason = True, f"the spend meter is unreadable ({exc})"
            if over:
                local = self.shelf.boot
                notes.append(f"Cloud refused: {reason}. Answering with {local.name} instead.")
                refusal = self._privacy_refusal(local, tag) or self._availability_refusal(local)
                if refusal:
                    return Route(None, refusal, notes)
                brain = local
        return Route(brain, None, notes)

    # -- ask -----------------------------------------------------------

    def ask(self, text: str, tag: str, explicit: str | None = None, history: list[dict] | None = None) -> Answer:
        r = self.route(tag, text, explicit)
        if r.brain is None:
            return Answer(None, r.refusal, r.notes)
        messages = list(history or []) + [{"role": "user", "content": text}]
        try:
            receipt = self.sender(
                r.brain,
                messages,
                system=load_persona(r.brain),
                status=self.statuses.get(r.brain.name),
                usd_to_eur=self.shelf.usd_to_eur,
            )
        except BrainError as exc:
            return Answer(None, f"{r.brain.name} couldn't answer: {exc}", r.notes)
        if receipt.cost_eur > 0:
            self.meter.add(receipt.cost_eur, r.brain.name)
        return Answer(receipt, None, r.notes + receipt.notes)
