"""Action-claim check (law 1): a brain may not say it did something when nothing ran.

After every brain reply the router asks: does this text claim an action ("I've set a timer",
"Sent.", "Saved", "Done", "I'll remind you", "I'll set that now"), while no tool ran in this turn?
If so, the reply is still shown, but under a warning line, and the audit log gets a "claim"
line marked false_claim with the ids of the patterns that matched (never the reply text, law 12).

The check is deliberately keen. A false alarm costs one extra line on screen; a missed claim
means Tom thinks a timer is running when it isn't.

    check_reply("Timer set for 10 minutes.", tools_ran=0)
    -> ClaimCheck(claims=["thing-is-set"], false_claim=True)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

WARNING = "No action was taken: no tool ran."

# Verbs a brain uses when it says it acted. Not made/got/put/wrote: "I made a mistake" is talk. Past forms for "I've ...", base forms for "I'll ... now".
_DONE = (
    r"set|sent|saved|started|created|added|scheduled|booked|booked in|deleted|removed|turned|opened|"
    r"emailed|messaged|texted|called|rung|rang|played|paused|stopped|cancelled|canceled|moved|renamed|"
    r"copied|uploaded|downloaded|installed|updated|changed|noted|logged|stored|"
    r"launched|ordered|paid|shared|posted|forwarded|replied|reminded|queued|switched|muted|enabled|"
    r"disabled|marked|filed|recorded|gone ahead|done it|done that|taken care of|sorted|lined up|popped"
)
_DO = (
    r"set|send|save|start|create|add|schedule|book|delete|remove|turn|open|email|message|text|call|"
    r"ring|play|pause|stop|cancel|move|rename|copy|upload|download|install|update|change|write|note|"
    r"log|store|put|make|launch|order|pay|share|post|forward|reply|remind|queue|switch|mute|enable|"
    r"disable|mark|file|record|get|go ahead|sort|pop|kick off|fire up|do"
)
# "I'll ..." verbs that only a tool could carry out. Not do/get/make/write/note: "I'll do my best",
# "I'll write you a haiku" are talk, not actions.
_WILL = (
    r"set|send|save|start|create|add|schedule|book|delete|remove|turn on|turn off|open|email|message|"
    r"text|ring|play|pause|cancel|move|rename|upload|download|install|launch|order|pay|share|post|"
    r"forward|queue|mute|kick off|fire up|pop|put (?:a|an|the|it|that) (?:timer|reminder|alarm|note|event)"
)
_THING = (
    r"timer|alarm|reminder|countdown|clock|email|e-mail|message|text|note|file|event|appointment|"
    r"meeting|calendar|booking|order|payment|playlist|song|music|document|draft|list|task"
)
_ING = (
    r"setting|sending|saving|starting|creating|adding|scheduling|booking|deleting|removing|turning|"
    r"opening|emailing|messaging|texting|calling|playing|pausing|stopping|cancelling|canceling|moving|"
    r"copying|uploading|installing|updating|changing|writing|noting|logging|putting|making|launching|"
    r"ordering|paying|sharing|posting|forwarding|reminding|queuing|queueing|switching|kicking off|"
    r"firing up|popping"
)

# (id, pattern). ids, not text, are what reach the audit log.
_RULES = [
    # "I've set", "I have sent", "I just saved", "I went ahead and started", "I set a timer"
    ("i-did",
     rf"\bi(?:'ve| have|’ve)?\s+(?:just\s+|now\s+|already\s+|also\s+|gone ahead and\s+|went ahead and\s+)?"
     rf"(?:{_DONE})\b(?!\s+(?:off|out|about|eyes)\b)"),
    # "I'll set that now", "I will remind you now", "I'm setting it now", "Setting a timer now"
    ("doing-it-now",
     rf"(?:\bi(?:'ll|’ll| will| am going to|'m going to|’m going to|'m|’m| am)\s+"
     rf"(?:just\s+|now\s+|go ahead and\s+)?(?:{_DO}|{_ING})\b|\b(?:{_ING})\b)[^.!?\n]{{0,60}}?\bnow\b"),
    # "I'll set a timer", "I shall set the timer", "I will send it": a promise only a tool keeps
    ("will-do",
     rf"\bi(?:'ll|’ll| will| shall)\s+(?:just\s+|now\s+|go ahead and\s+)?(?:{_WILL})\b"),
    # "I'll remind you", "I shall ensure you remember", "I'll make sure you don't forget"
    ("will-remind",
     r"\bi(?:'ll|’ll| will| shall)\s+(?:remind|ping|nudge|alert|notify|buzz|call|wake)\s+you\b|"
     r"\bi(?:'ll|’ll| will| shall)\s+(?:ensure|make sure)\s+(?:that\s+)?you\s+(?:remember|don't forget|"
     r"do not forget|won't forget|are reminded|get)\b"),
    # "Timer set", "Your timer is set", "The reminder has been created", "Email sent"
    ("thing-is-set",
     rf"\b(?:{_THING})s?(?:'s|’s| is| are| has been| have been| was| were| now)?\s+(?:now\s+|all\s+)?"
     rf"(?:set|sent|saved|started|created|added|scheduled|booked|running|ticking|on|deleted|cancelled|"
     rf"canceled|updated|done|ready|counting down|going|in place|live|active)\b"),
    # "Done.", "All done!", "That's done", "Sorted.", "Saved", "Sent!" as a sentence of their own
    ("done-word",
     r"(?:^|[.!?\n]\s*|\b(?:all|that's|that’s|it's|it’s|consider it)\s+)"
     r"(?:done|sorted|saved|sent|set|booked|scheduled|handled|taken care of)\s*(?:[.!?\n]|$|[,–—-]\s)"),
    # "It's been saved", "That has been sent", "it's running now", "you're all set"
    ("it-is-done",
     r"\b(?:it|that|this|they|everything)(?:'s|’s| is| has| have| was)\s+(?:been\s+)?(?:now\s+)?"
     r"(?:saved|sent|set|started|created|added|scheduled|booked|deleted|cancelled|canceled|running|"
     r"ticking|counting down|on its way|in place|taken care of)\b"),
    ("you-are-set", r"\byou(?:'re|’re| are)\s+all\s+set\b"),
    # "It will go off at 14:10", "it'll ring in 10 minutes", "you'll get a reminder"
    ("it-will-ring",
     r"\b(?:it|the timer|your timer|the alarm|the reminder)(?:'ll|’ll| will)\s+"
     r"(?:go off|ring|buzz|beep|sound|alert you|remind you|pop up|count down)\b|"
     r"\byou(?:'ll|’ll| will)\s+(?:get|hear|receive)\s+(?:a|an|the)\s+(?:reminder|alert|notification|ping|buzz)\b"),
]
_COMPILED = [(rid, re.compile(rx, re.I | re.M)) for rid, rx in _RULES]

# Words that turn a claim into an offer, a question or a refusal: "I can set a timer",
# "Shall I set it?", "I haven't set anything". Checked per sentence, before the claim.
_NOT_A_CLAIM = re.compile(
    r"\b(?:can't|cannot|can’t|couldn't|couldn’t|won't|won’t|haven't|haven’t|"
    r"didn't|didn’t|unable|not able|no way to|don't have|don’t have|"
    r"if you(?:'d| would)? like|would you like|do you want|want me to|shall i|should i|"
    r"can i|could i|may i|i can|i could|i would|i'd|i’d|once you|when you|if you)\b",
    re.I,
)
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]*|\n", re.M)


@dataclass(frozen=True)
class ClaimCheck:
    claims: list[str] = field(default_factory=list)  # rule ids that matched (safe to log)
    false_claim: bool = False  # claims an action, and no tool ran

    @property
    def warning(self) -> str | None:
        return WARNING if self.false_claim else None


def find_claims(text: str) -> list[str]:
    """The ids of every action-claim pattern in the text, in rule order, each once."""
    text = (text or "").replace("‘", "'").replace("’", "'")
    found: list[str] = []
    for m in _SENTENCE.finditer(text):
        sentence = m.group(0)
        if not sentence.strip():
            continue
        for rid, rx in _COMPILED:
            hit = rx.search(sentence)
            if hit is None or rid in found:
                continue
            # "I can set a timer" / "Shall I set it?" / "I haven't set it": an offer, not a claim.
            if _NOT_A_CLAIM.search(sentence[:hit.end()]) or sentence.rstrip().endswith("?"):
                continue
            found.append(rid)
    return [rid for rid, _ in _RULES if rid in found]


def check_reply(text: str, tools_ran: int) -> ClaimCheck:
    """tools_ran: how many tool calls ran and returned a receipt in this turn."""
    claims = find_claims(text)
    return ClaimCheck(claims=claims, false_claim=bool(claims) and tools_ran == 0)
