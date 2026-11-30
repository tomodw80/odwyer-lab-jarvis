"""The router: picks which brain answers, and refuses when a law says no.

Order of decisions for every request:
  1. The request's privacy tag must be public, personal or work.
  2. Tom's explicit choice ("use the smart brain", or --brain) wins; otherwise the boot brain.
  3. Privacy (law 8): work never leaves the machine; a brain only sees tags in its allowed_tags;
     personal goes to a cloud brain only if privacy.personal_allowed_cloud_brains names it.
     An Ollama brain on any other host (a GPU box at home) counts as off the machine: same rules.
  4. A brain whose model wasn't on the live list is unavailable, never swapped (law 3).
  5. Spend: past monthly_spend_limit_eur, cloud is refused and the local brain answers.
The model never sees or influences any of this.

Every call (and every refusal) is one line in the audit log, without message content (law 12).
A call in flight runs under the kill switch, so "stand down" cancels it at once (law 6).

Memory (core/memory.py): before the brain is asked, Tom's notes are searched, but only notes
whose tag that brain may see under the rules above (law 8), and work notes only when the
conversation is tagged work: the same rule the galaxy follows. Talk-only brains get none (law 7).
If notes are used, the request's tag is raised to the most private of them, so the audit line and
the conversation history carry the right tag, and the answer lists the notes it was given.

After the reply, the action-claim check (law 1, core/claims.py): a reply that says it did
something when no tool ran this turn gets a warning line, and a "claim" line in the audit log.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from core.audit import AuditError
from core.brains import TAGS, Brain, BrainError, LiveStatus, Receipt, Shelf, load_persona, send
from core.claims import check_reply
from core.killswitch import StoodDown
from core.memory import raise_tag
from core.meter import Meter, MeterError

_CHOICE = re.compile(r"\buse (?:the )?([a-z][\w ]*?) brain\b", re.IGNORECASE)
# The same phrase plus the little words that join it to the question ("to", "for this:", ", ").
_CHOICE_PHRASE = re.compile(_CHOICE.pattern + r"(?:\s+(?:for this|to|for|and|please)\b)?\s*[:,;.\-]*\s*",
                            re.IGNORECASE)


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
    question: str | None = None  # what the brain was actually sent, routing words removed
    warning: str | None = None  # set when the reply claims an action no tool carried out (law 1)
    tag: str | None = None  # the request's tag, raised to the most private note it used
    sources: list[dict] = field(default_factory=list)  # the notes the brain was given


def strip_choice(text: str) -> str:
    """Take "use the fast brain" out of Tom's words: that's for the router, not the brain.

    The brain is told which brain it is in the system prompt instead. If nothing would be left,
    the words go through unchanged.
    """
    text = text or ""
    m = _CHOICE_PHRASE.search(text)
    if not m:
        return text
    before, after = text[:m.start()], text[m.end():]
    out = before + after if after.strip() else before.rstrip(" ,;:-")
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return out or text


def parse_choice(text: str) -> str | None:
    """Pull an explicit brain request out of Tom's words, e.g. 'use the smart brain'."""
    m = _CHOICE.search(text or "")
    return m.group(1).strip() if m else None


class Router:
    def __init__(self, shelf: Shelf, statuses: dict[str, LiveStatus], meter: Meter, sender=send,
                 audit=None, switch=None, recall=None):
        self.shelf = shelf
        self.recall = recall  # (question, tag, allowed tags) -> (Recall | None, notes); see core.memory
        self.statuses = statuses
        self.meter = meter
        self.sender = sender
        self.audit = audit
        self.switch = switch

    # -- rules ---------------------------------------------------------

    def _privacy_refusal(self, brain: Brain, tag: str) -> str | None:
        if tag == "work" and not brain.is_local:
            return f"Refused: work content never leaves this machine, so {brain.name} can't have it (law 8)."
        # The checks below lean on config; the one above leans only on where the brain lives.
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
                off = self.shelf.find_disabled(wanted)
                if off is not None:
                    return Route(None, f"Refused: the {off.name} brain is switched off in config.yaml.")
                return Route(None, f"Refused: there's no brain called '{wanted}' on the shelf.")
        else:
            brain = self.shelf.boot

        refusal = self._privacy_refusal(brain, tag) or self._availability_refusal(brain)
        if refusal:
            return Route(None, refusal)

        notes = []
        if brain.provider != "ollama":  # Ollama brains are free wherever they run; only paid ones count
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

    def _log(self, tag: str, brain: Brain | None, result: str, receipt: Receipt | None = None,
             seconds: float = 0.0) -> None:
        if self.audit is None:
            return
        try:
            if receipt is not None:
                self.audit.brain(brain=receipt.brain, model=receipt.model, tag=tag,
                                 tokens_in=receipt.tokens_in, tokens_out=receipt.tokens_out,
                                 cost_eur=receipt.cost_eur, cost_usd=receipt.cost_usd,
                                 seconds=receipt.seconds, result=result,
                                 receipt=receipt.reply_id or f"reply from {receipt.model}")
            else:
                # No reply, so no model id to report: never fill it in from config (law 2).
                self.audit.brain(brain=brain.name if brain else None, model=None, tag=tag,
                                 seconds=seconds, result=result)
        except AuditError:
            pass  # talk only; tool calls are the ones that fail closed

    def _log_false_claim(self, tag: str, receipt: Receipt, claims: list[str], tools_ran: int) -> None:
        if self.audit is None:
            return
        try:
            # Pattern ids only, never the reply's words (law 12).
            self.audit.write("claim", brain=receipt.brain, model=receipt.model, tag=tag,
                             result="false_claim", claims=claims, tools_ran=tools_ran,
                             receipt=receipt.reply_id or f"reply from {receipt.model}")
        except AuditError:
            pass

    def ask(self, text: str, tag: str, explicit: str | None = None, history: list[dict] | None = None,
            tools_ran: int = 0) -> Answer:
        """tools_ran: tool calls that ran and returned a receipt in this turn. Brains can't call
        tools yet, so it is 0 for now; the tool loop must pass the real count when it lands."""
        r = self.route(tag, text, explicit)
        if r.brain is None:
            self._log(tag, None, "refused")
            return Answer(None, r.refusal, r.notes)
        question = strip_choice(text)
        content, notes, sources = question, list(r.notes), []
        if self.recall is not None and not r.brain.talk_only:
            # The brain may only be given notes whose tag it could be sent directly (law 8).
            allowed = frozenset(t for t in TAGS if self._privacy_refusal(r.brain, t) is None
                                and (t != "work" or tag == "work"))  # work notes only in work chats
            found, memory_notes = self.recall(question, tag, allowed)
            notes += memory_notes
            if found is not None and found.hits:
                if any(h.tag not in allowed for h in found.hits):  # never: belt and braces
                    return Answer(None, "Refused: memory offered a note this brain may not see (law 8).", notes)
                tag = raise_tag(tag, found.tag)
                content = f"{found.block()}\n\nTom's message:\n{question}"
                sources = found.sources()
        messages = list(history or []) + [{"role": "user", "content": content}]
        kwargs = dict(
            system=load_persona(r.brain),
            status=self.statuses.get(r.brain.name),
            usd_to_eur=self.shelf.usd_to_eur,
        )
        started = time.perf_counter()
        try:
            if self.switch is not None:
                # Talking is allowed while stood down; only the call in flight is cancelled.
                receipt = self.switch.run(lambda: self.sender(r.brain, messages, **kwargs),
                                          name=f"brain-{r.brain.name}", allow_when_stopped=True)
            else:
                receipt = self.sender(r.brain, messages, **kwargs)
        except StoodDown:
            self._log(tag, r.brain, "cancelled", seconds=time.perf_counter() - started)
            return Answer(None, f"Stopped: you told me to stand down, so I dropped the {r.brain.name} brain's answer.",
                          notes, tag=tag)
        except BrainError as exc:
            self._log(tag, r.brain, "error", seconds=time.perf_counter() - started)
            return Answer(None, f"{r.brain.name} couldn't answer: {exc}", notes, tag=tag)
        if receipt.cost_eur > 0:
            self.meter.add(receipt.cost_eur, r.brain.name)
        self._log(tag, r.brain, "ok", receipt)
        claim = check_reply(receipt.text, tools_ran)
        if claim.false_claim:
            self._log_false_claim(tag, receipt, claim.claims, tools_ran)
        return Answer(receipt, None, notes + receipt.notes, question, warning=claim.warning, tag=tag,
                      sources=sources)
