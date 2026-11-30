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

Streaming (ask_stream): the same decisions, then the reply comes out a sentence at a time through
the sentence gate. Each sentence is checked by core/claims.py before it is released; one that
claims an action no tool performed is released flagged (shown as a warning, never as plain text,
and marked speak=False so a voice skips it). The whole-reply check still runs at the end.
Stand-down or a newer message closes the connection to the brain, and a paid brain's partial
reply is still billed, on a conservative count.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

from core.audit import AuditError
from core.brains import (
    TAGS, Brain, BrainError, LiveStatus, Receipt, Shelf, StreamHandle, load_persona, send, stream,
)
from core.claims import check_reply
from core.killswitch import StoodDown
from core.memory import raise_tag
from core.meter import Meter, MeterError
from core.sentences import SentenceSplitter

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
    ended: str = "completed"  # streams: completed | stopped | cancelled
    sentences: int = 0  # streams: units released
    flagged: int = 0  # streams: units released flagged by the claim check
    first_seconds: float | None = None  # streams: from the call starting to the first sentence
    words: int = 0  # streams: words of visible text written
    words_per_second: float | None = None  # streams: writing speed, first word to last (voice margin)
    stop_seconds: float | None = None  # streams: from the stop to the brain's connection closing


@dataclass
class _Prepared:
    """Everything decided before a brain is called: the same for ask() and ask_stream()."""
    brain: Brain
    tag: str
    question: str
    messages: list[dict]
    kwargs: dict
    notes: list[str]
    sources: list[dict]


def _whole_reply_streamer(sender):
    def streamer(brain, messages, *, on_text, handle, **kwargs):
        receipt = sender(brain, messages, **kwargs)
        if not handle.cancelled.is_set():
            on_text(receipt.text)
        handle.model = receipt.model
        handle.receipt = receipt
        handle.closed_at = time.perf_counter()
        handle.closed.set()
        return receipt
    return streamer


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
                 audit=None, switch=None, recall=None, streamer=None):
        self.shelf = shelf
        self.recall = recall  # (question, tag, allowed tags) -> (Recall | None, notes); see core.memory
        self.statuses = statuses
        self.meter = meter
        self.sender = sender
        # A router given only a sender (tests, a brain that can't stream) streams the whole reply
        # as one piece through the same sentence gate.
        self.streamer = streamer or (stream if sender is send else _whole_reply_streamer(sender))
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
             seconds: float = 0.0, **counts) -> None:
        """counts: numbers only (sentences, flagged, ...), never content (law 12)."""
        if self.audit is None:
            return
        try:
            if receipt is not None:
                self.audit.brain(brain=receipt.brain, model=receipt.model or None, tag=tag,
                                 tokens_in=receipt.tokens_in, tokens_out=receipt.tokens_out,
                                 cost_eur=receipt.cost_eur, cost_usd=receipt.cost_usd,
                                 seconds=receipt.seconds, result=result,
                                 receipt=receipt.reply_id or (f"reply from {receipt.model}" if receipt.model
                                                              else None), **counts)
            else:
                # No reply, so no model id to report: never fill it in from config (law 2).
                self.audit.brain(brain=brain.name if brain else None, model=None, tag=tag,
                                 seconds=seconds, result=result, **counts)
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

    def _prepare(self, text: str, tag: str, explicit: str | None,
                 history: list[dict] | None) -> _Prepared | Answer:
        """Route, apply the privacy rules and recall notes. Returns an Answer only to refuse."""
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
        return _Prepared(r.brain, tag, question, messages, kwargs, notes, sources)

    def ask(self, text: str, tag: str, explicit: str | None = None, history: list[dict] | None = None,
            tools_ran: int = 0) -> Answer:
        """tools_ran: tool calls that ran and returned a receipt in this turn. Brains can't call
        tools yet, so it is 0 for now; the tool loop must pass the real count when it lands."""
        prep = self._prepare(text, tag, explicit, history)
        if isinstance(prep, Answer):
            return prep
        r, tag, question, messages, kwargs = prep, prep.tag, prep.question, prep.messages, prep.kwargs
        notes, sources = prep.notes, prep.sources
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

    # -- streaming -----------------------------------------------------

    def ask_stream(self, text: str, tag: str, explicit: str | None = None,
                   history: list[dict] | None = None, tools_ran: int = 0,
                   on_event: Callable[[dict], None] | None = None,
                   handle: StreamHandle | None = None) -> Answer:
        """ask(), a sentence at a time. on_event gets, from the worker thread:
             {"kind": "start", "brain": name}                       as the brain call begins
             {"kind": "draft", "text"}       each new piece as it arrives: NOT yet checked, so the
                                             window shows it dimmed and a voice never gets it
             {"kind": "sentence", "n", "text", "unit", "flagged", "claims", "speak"}  per unit
        handle.cancel("cancelled") stops it for a newer message; stand-down stops it too.
        The returned Answer says how it ended, and its receipt carries what was really shown."""
        on_event = on_event or (lambda _e: None)
        handle = handle or StreamHandle()
        prep = self._prepare(text, tag, explicit, history)
        if isinstance(prep, Answer):
            return prep
        brain, tag = prep.brain, prep.tag
        splitter = SentenceSplitter()
        released: list[str] = []
        counts = {"sentences": 0, "flagged": 0}
        clock = {"start": time.perf_counter(), "first": None, "first_word": None, "last_word": None}

        def release(units) -> None:
            for u in units:
                if handle.cancelled.is_set():
                    return  # nothing more is shown once Tom has stopped it
                check = check_reply(u.text, tools_ran)
                counts["sentences"] += 1
                counts["flagged"] += int(check.false_claim)
                if clock["first"] is None:
                    clock["first"] = round(time.perf_counter() - clock["start"], 3)
                released.append(u.text)
                on_event({"kind": "sentence", "n": counts["sentences"], "text": u.text, "unit": u.kind,
                          "flagged": check.false_claim, "claims": list(check.claims),
                          # a voice says plain sentences only: never a flagged claim, never code
                          "speak": u.kind == "text" and not check.false_claim})

        def on_text(piece: str) -> None:
            if handle.cancelled.is_set():
                return
            now = time.perf_counter()
            if clock["first_word"] is None and piece.strip():
                clock["first_word"] = now
            clock["last_word"] = now
            on_event({"kind": "draft", "text": piece})
            release(splitter.feed(piece))

        on_event({"kind": "start", "brain": brain.name})
        call = lambda: self.streamer(brain, prep.messages, on_text=on_text, handle=handle,  # noqa: E731
                                     **prep.kwargs)
        stood_down = False
        try:
            if self.switch is not None:
                receipt = self.switch.run(call, name=f"brain-{brain.name}", allow_when_stopped=True,
                                          on_cancel=lambda: handle.cancel("stopped"))
            else:
                receipt = call()
        except StoodDown:
            stood_down = True
            handle.cancel("stopped")
            handle.closed.wait(5)  # the connection closes in well under a second; the bill needs its counts
            receipt = handle.receipt
        except BrainError as exc:
            self._log(tag, brain, "error", seconds=time.perf_counter() - clock["start"], streamed=True, **counts)
            return Answer(None, f"{brain.name} couldn't answer: {exc}", prep.notes, tag=tag,
                          sentences=counts["sentences"], flagged=counts["flagged"],
                          first_seconds=clock["first"])
        if receipt is None:  # the worker never got far enough to count anything
            receipt = Receipt(text="", brain=brain.name, model="", tokens_in=0, tokens_out=0, cost_usd=0.0,
                              cost_eur=0.0, seconds=round(time.perf_counter() - clock["start"], 2),
                              ended="stopped")
        ended = "stopped" if stood_down else receipt.ended
        if ended == "completed":
            release(splitter.flush())
        receipt.text = "".join(released)  # what Tom really saw, thinking already removed
        receipt.ended = ended
        words = len(receipt.text.split())
        span = (clock["last_word"] - clock["first_word"]) if clock["first_word"] else 0.0
        wps = round(words / span, 2) if span > 0.05 and words > 1 else None
        if receipt.cost_eur > 0:  # partial replies too: stopping early never dodges the cap
            self.meter.add(receipt.cost_eur, brain.name)
        self._log(tag, brain, ended, receipt, streamed=True, estimated=receipt.estimated,
                  first_sentence_s=clock["first"], stop_s=handle.stop_seconds, words=words,
                  words_per_second=wps, **counts)
        claim = check_reply(receipt.text, tools_ran)
        if claim.false_claim:
            self._log_false_claim(tag, receipt, claim.claims, tools_ran)
        notes = prep.notes + receipt.notes
        if receipt.estimated and receipt.cost_eur > 0:
            notes.append(f"Stopped early: billed on a conservative count of {receipt.tokens_out} output tokens.")
        return Answer(receipt, None, notes, prep.question, warning=claim.warning, tag=tag,
                      sources=prep.sources, ended=ended, sentences=counts["sentences"],
                      flagged=counts["flagged"], first_seconds=clock["first"],
                      stop_seconds=handle.stop_seconds, words=words, words_per_second=wps)
