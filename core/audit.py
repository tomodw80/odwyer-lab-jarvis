"""The audit log: one append-only JSONL file per day in data_dir/audit/ (law 12).

Every tool call and every brain call gets one line. A line holds what happened and the proof
(receipt), never message content (law 12), never secrets (law 9), and for work items only
counts and ids (law 10).

Each line carries "h", a hash of the previous line's "h" plus this line, so a line that is
edited or removed later breaks the chain and verify_day() says where.

    log = AuditLog(data_dir / "audit")
    log.tool(tool="email.send", tier="ACT", tag="personal", decision="asked", ...)
    log.brain(brain="local", model="qwen3.5:9b", tag="work", tokens_in=10, ...)
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import tempfile
import threading
from pathlib import Path

DECISIONS = ("ran", "asked", "approved", "denied", "refused")
_GENESIS = "0" * 16


class AuditError(Exception):
    """The audit log can't be written. The gate refuses tool calls until it can (law 12)."""


# ---------------------------------------------------------------- summaries (no secrets, no content)

_SECRET_KEY = re.compile(r"pass(word|phrase)?|pwd|secret|token|api[_-]?key|auth|credential|cookie|pin\b", re.I)
_EMAIL = re.compile(r"\b([A-Za-z0-9])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_LONG_NUMBER = re.compile(r"\+?\d[\d \-]{6,}\d")  # phone, card, account numbers
_SECRETISH = re.compile(
    r"\b(sk-[A-Za-z0-9_\-]{8,}|gh[pousr]_[A-Za-z0-9]{8,}|xox[a-z]-[A-Za-z0-9\-]{8,}|"
    r"AKIA[0-9A-Z]{12,}|eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]+|[A-Za-z0-9+/_\-]{32,})"
)
_LIMITS = {"public": 60, "personal": 24}


def scrub(text: str) -> str:
    """Mask things that must never reach a log: keys, email addresses, long numbers."""
    text = _SECRETISH.sub("[secret]", text)
    text = _EMAIL.sub(lambda m: f"{m.group(1)}***@{m.group(2)}", text)
    return _LONG_NUMBER.sub("[number]", text)


def _summarise_value(value, tag: str) -> str:
    if isinstance(value, (bool, int, float)) or value is None:
        return "<value>" if tag == "work" else repr(value)
    if isinstance(value, (list, tuple, set)):
        return f"<{len(value)} items>"
    if isinstance(value, dict):
        return f"<{len(value)} fields>"
    text = str(value)
    if tag == "work":
        return f"<{len(text)} chars>"
    flat = scrub(" ".join(text.split()))
    limit = _LIMITS.get(tag, _LIMITS["personal"])
    if len(flat) > limit:
        return f"{flat[:limit]}... ({len(text)} chars)"
    return flat


def summarise(data, tag: str = "personal") -> str:
    """A short, safe summary of tool input or output.

    public:   values cut to 60 chars, secrets, emails and long numbers masked
    personal: the same, cut to 24 chars
    work:     field names and sizes only, never content (law 10)
    """
    if data is None:
        return ""
    if isinstance(data, dict):
        parts = []
        for key, value in data.items():
            if _SECRET_KEY.search(str(key)):
                parts.append(f"{key}=[secret]")
            else:
                parts.append(f"{key}={_summarise_value(value, tag)}")
        return ", ".join(parts)
    return _summarise_value(data, tag)


# ---------------------------------------------------------------- the log


def _now() -> datetime.datetime:
    return datetime.datetime.now().astimezone()


def _hash(prev: str, record: dict) -> str:
    body = json.dumps(record, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256((prev + body).encode("ascii")).hexdigest()[:16]


def _last_hash(path: Path) -> str:
    """The "h" of the last complete line in the file, or the genesis value."""
    if not path.exists():
        return _GENESIS
    with open(path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(max(0, size - 8192))
        tail = fh.read().splitlines()
    for raw in reversed(tail):
        try:
            return json.loads(raw)["h"]
        except (ValueError, KeyError):
            continue  # a torn last line from a crash; chain from the last good one
    return _GENESIS


def _ends_torn(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    with open(path, "rb") as fh:
        fh.seek(-1, os.SEEK_END)
        return fh.read(1) != b"\n"


class AuditLog:
    def __init__(self, folder: Path | str, clock=_now):
        self.folder = Path(folder)
        self.clock = clock
        self._lock = threading.Lock()

    def path_for(self, day: datetime.date) -> Path:
        return self.folder / f"{day.isoformat()}.jsonl"

    def write(self, kind: str, **fields) -> dict:
        """Append one line. Raises AuditError if it can't be written."""
        now = self.clock()
        record = {"time": now.isoformat(timespec="milliseconds"), "kind": kind, **fields}
        try:
            json.dumps(record, ensure_ascii=True)
        except (TypeError, ValueError) as exc:
            raise AuditError(f"audit record isn't plain data ({exc})")
        path = self.path_for(now.date())
        with self._lock:
            try:
                self.folder.mkdir(parents=True, exist_ok=True)
                record["h"] = _hash(_last_hash(path), record)
                line = json.dumps(record, ensure_ascii=True) + "\n"
                if _ends_torn(path):
                    line = "\n" + line  # never glue a good line onto a crash fragment
                # "a" mode: the OS only ever adds to the end of the file.
                with open(path, "a", encoding="ascii", newline="\n") as fh:
                    fh.write(line)
                    fh.flush()
                    os.fsync(fh.fileno())
            except OSError as exc:
                raise AuditError(f"can't write the audit log in {self.folder} ({type(exc).__name__})")
        return record

    def tool(self, *, tool: str, tier: str, tag: str, decision: str, input: str = "",
             result: str = "", receipt: str | None = None, **extra) -> dict:
        if decision not in DECISIONS:
            raise ValueError(f"decision must be one of {', '.join(DECISIONS)}")
        return self.write("tool", tool=tool, tier=tier, tag=tag, decision=decision,
                          input=input, result=result, receipt=receipt, **extra)

    def brain(self, *, brain: str | None, model: str | None, tag: str, tokens_in: int = 0,
              tokens_out: int = 0, cost_eur: float = 0.0, cost_usd: float = 0.0,
              seconds: float = 0.0, result: str = "ok", receipt: str | None = None, **extra) -> dict:
        return self.write("brain", brain=brain, model=model, tag=tag, tokens_in=tokens_in,
                          tokens_out=tokens_out, cost_eur=round(cost_eur, 8),
                          cost_usd=round(cost_usd, 8), seconds=round(seconds, 3),
                          result=result, receipt=receipt, **extra)

    def probe(self) -> None:
        """Prove the folder is writable without touching any day's log. Raises AuditError."""
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.folder, prefix=".probe-")
            os.close(fd)
            os.remove(tmp)
        except OSError as exc:
            raise AuditError(f"audit folder {self.folder} isn't writable ({type(exc).__name__})")

    def read_day(self, day: datetime.date) -> list[dict]:
        path = self.path_for(day)
        if not path.exists():
            return []
        out = []
        with open(path, encoding="ascii", errors="replace") as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue  # a crash fragment
        return out

    def verify_day(self, day: datetime.date) -> tuple[bool, str]:
        """Walk the hash chain. Returns (ok, message)."""
        path = self.path_for(day)
        if not path.exists():
            return True, "no log for that day"
        prev = _GENESIS
        good, torn = 0, []
        with open(path, encoding="ascii", errors="replace") as fh:
            lines = [ln for ln in fh if ln.strip()]
        for n, line in enumerate(lines, 1):
            try:
                record = json.loads(line)
                h = record.pop("h")
            except (ValueError, KeyError, AttributeError):
                # A crash mid-write leaves a fragment. The chain skips it, so removing or
                # editing a real line is still caught.
                torn.append(n)
                continue
            if _hash(prev, record) != h:
                return False, f"chain broken at line {n}: a line was edited, removed or inserted"
            prev = h
            good += 1
        msg = f"{good} lines ok"
        if torn:
            msg += f"; torn line(s) {', '.join(map(str, torn))} from a crash while writing"
        return True, msg
