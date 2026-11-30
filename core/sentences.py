"""Streaming text into sentences, and keeping thinking out of sight.

A brain's reply arrives a few characters at a time. The sentence gate (core/router.py) feeds it
through two filters before anything reaches Tom:

  ThinkFilter     drops <think>...</think> (and <thinking>...</thinking>) sections, even when a
                  tag is split across two chunks. Thinking is never shown, stored or spoken.
  SentenceSplitter
                  releases one unit at a time: a sentence, a list item, or a whole code block
                  (released only once its closing ``` arrives).

What doesn't end a sentence: "Mr." and other titles, "e.g." / "i.e.", decimals (3.5), times
(11:30), dotted names and URLs (example.com/a.b), an initial ("J. Smith"), a list marker
("1. "), and an ellipsis followed by a lowercase word. A sentence end is only certain once the
next word has started, so the splitter waits for it; flush() releases whatever is left.

Every unit keeps its exact text, the whitespace after it included, so joining the units gives
back the reply character for character.

    s = SentenceSplitter()
    s.feed("Hello Mr. Smith. It's 3.5 de")   -> [Unit("Hello Mr. Smith. ", "text")]
    s.feed("grees.")                          -> []
    s.flush()                                 -> [Unit("It's 3.5 degrees.", "text")]
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Words that end with a dot but don't end a sentence (compared lowercase, without the dot).
ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "vs", "v", "e.g", "i.e", "eg", "ie",
    "etc", "approx", "fig", "no", "nos", "vol", "ch", "cf", "al", "ca", "dept", "est", "gen",
    "gov", "lt", "col", "sgt", "rev", "hon", "inc", "ltd", "co", "jan", "feb", "mar", "apr",
    "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "mon", "tue", "wed", "thu", "fri",
    "sat", "sun", "a.m", "p.m", "u.s", "u.k",
}
_TERMINATORS = ".!?…"
_CLOSERS = "\"')]}”’»*_"
_FENCE = re.compile(r"(?m)^[ \t]*(```|~~~)")
_LIST_MARKER = re.compile(r"^\s*(?:\d{1,3}|[a-zA-Z]|[ivxlcdm]{1,5})$")
MAX_UNIT = 320  # a run-on with no full stop is released at a comma or space past this length


@dataclass(frozen=True)
class Unit:
    text: str
    kind: str = "text"  # "text" (a sentence or list item) or "code" (a whole fenced block)


class SentenceSplitter:
    def __init__(self, max_unit: int = MAX_UNIT):
        self.buf = ""
        self.max_unit = max_unit

    def feed(self, text: str) -> list[Unit]:
        self.buf += text or ""
        return self._drain(final=False)

    def flush(self) -> list[Unit]:
        out = self._drain(final=True)
        if self.buf:
            kind = "code" if _FENCE.match(self.buf) else "text"
            if self.buf.strip():
                out.append(Unit(self.buf, kind))
            elif out:
                out[-1] = Unit(out[-1].text + self.buf, out[-1].kind)
            self.buf = ""
        return out

    # -- internals ---------------------------------------------------------

    def _drain(self, final: bool) -> list[Unit]:
        out: list[Unit] = []
        while self.buf:
            cut = self._next_cut(final)
            if cut is None:
                break
            end, kind = cut
            unit, self.buf = self.buf[:end], self.buf[end:]
            if unit.strip():
                out.append(Unit(unit, kind))
            elif out:  # stray whitespace joins the unit before it
                out[-1] = Unit(out[-1].text + unit, out[-1].kind)
            else:
                self.buf = unit + self.buf
                break
        return out

    def _next_cut(self, final: bool) -> tuple[int, str] | None:
        buf = self.buf
        start = len(buf) - len(buf.lstrip())
        fence = _FENCE.match(buf, start) if start == 0 or buf[start - 1] == "\n" else None
        if fence:
            return self._code_cut(fence, final)
        nxt = _FENCE.search(buf, start)
        limit = nxt.start() if nxt else len(buf)
        cut = self._sentence_cut(buf, start, limit, final or nxt is not None)
        if cut is not None:
            return cut, "text"
        if nxt is not None:  # prose that runs straight into a code block ends there
            return (nxt.start(), "text") if buf[:nxt.start()].strip() else None
        if limit - start > self.max_unit:
            return self._long_cut(buf, start), "text"
        return None

    def _code_cut(self, fence: re.Match, final: bool) -> tuple[int, str] | None:
        buf, mark = self.buf, fence.group(1)
        line_end = buf.find("\n", fence.end())
        if line_end < 0:
            return (len(buf), "code") if final else None
        close = re.compile(rf"(?m)^[ \t]*{re.escape(mark)}[ \t]*$")
        m = close.search(buf, line_end + 1)
        if m is None:
            return (len(buf), "code") if final else None
        end = m.end()
        if end < len(buf) and buf[end] == "\n":
            end += 1
        elif end == len(buf) and not final:
            return None  # the closing line might not be finished yet
        return self._swallow_space(end, final), "code"

    def _swallow_space(self, end: int, final: bool) -> int:
        """Take the whitespace after a unit along with it."""
        buf = self.buf
        while end < len(buf) and buf[end] in " \t\r\n":
            end += 1
        return end

    def _sentence_cut(self, buf: str, start: int, limit: int, final: bool) -> int | None:
        i = start
        while i < limit:
            ch = buf[i]
            if ch == "\n":
                end = i + 1
                while end < limit and buf[end] in " \t\r\n":
                    end += 1
                if end == limit and not final:
                    return None  # wait: more blank lines may follow
                return end
            if ch in _TERMINATORS:
                j = i
                while j < limit and buf[j] in _TERMINATORS:
                    j += 1
                while j < limit and buf[j] in _CLOSERS:
                    j += 1
                if j == limit:
                    return limit if final else None
                if buf[j] not in " \t\r\n":
                    i = j  # 3.5, example.com, 11:30-ish, "e.g." mid-word
                    continue
                k = j
                while k < limit and buf[k] in " \t":
                    k += 1
                if k < limit and buf[k] in "\r\n":
                    i = k  # the newline rule takes it from here
                    continue
                if k == limit:
                    if not final:
                        return None  # the next word decides
                    return limit
                if self._ends_sentence(buf, start, i, j, k):
                    return k
                i = k
                continue
            i += 1
        return None

    @staticmethod
    def _ends_sentence(buf: str, start: int, i: int, j: int, k: int) -> bool:
        """buf[i] is the first terminator, buf[j:k] the spaces, buf[k] the next word's first char."""
        nxt = buf[k]
        if nxt.islower():
            return False  # "e.g. the", "... and then"
        run = buf[i:j].rstrip(_CLOSERS)
        if run == ".":
            line_start = buf.rfind("\n", start, i) + 1
            word = re.split(r"[\s(\[\"']", buf[max(line_start, start):i])[-1]
            if word.lower().rstrip(".") in ABBREVIATIONS:
                return False
            if len(word) == 1 and word.isalpha() and word.isupper():
                return False  # an initial: "J. Smith"
            if _LIST_MARKER.match(buf[max(line_start, start):i]):
                return False  # "1. Eggs" at the start of a line
        return True

    def _long_cut(self, buf: str, start: int) -> int:
        window = buf[start:start + self.max_unit]
        for sep in ("; ", ", ", " — ", " - ", " "):
            pos = window.rfind(sep)
            if pos > self.max_unit // 3:
                return start + pos + len(sep)
        return start + self.max_unit


class ThinkFilter:
    """Removes <think>...</think> sections from streamed text. Holds back a possible half tag."""

    OPEN = ("<think>", "<thinking>")
    CLOSE = ("</think>", "</thinking>")

    def __init__(self):
        self.buf = ""
        self.inside = False
        self.dropped = 0  # characters of thinking thrown away (a count only, for the audit log)

    def feed(self, text: str) -> str:
        self.buf += text or ""
        out = []
        while self.buf:
            tags = self.CLOSE if self.inside else self.OPEN
            low = self.buf.lower()
            hits = [(low.find(t), t) for t in tags if low.find(t) >= 0]
            if hits:
                pos, tag = min(hits)
                if self.inside:
                    self.dropped += pos
                else:
                    out.append(self.buf[:pos])
                self.buf = self.buf[pos + len(tag):]
                self.inside = not self.inside
                continue
            keep = self._partial_tag(low, tags)
            body, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
            if self.inside:
                self.dropped += len(body)
            else:
                out.append(body)
            break
        return "".join(out)

    def flush(self) -> str:
        rest, self.buf = self.buf, ""
        if self.inside:
            self.dropped += len(rest)
            return ""
        return rest

    @staticmethod
    def _partial_tag(low: str, tags: tuple[str, ...]) -> int:
        """Length of the longest end of the text that could be the start of a tag."""
        best = 0
        for tag in tags:
            for n in range(min(len(tag) - 1, len(low)), 0, -1):
                if low.endswith(tag[:n]):
                    best = max(best, n)
                    break
        return best
