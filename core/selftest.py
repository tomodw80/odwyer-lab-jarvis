"""A harmless ACT-tier tool, so the confirmation card can be tested end to end.

selftest.write_note writes one fixed line of text (nothing of Tom's, no message content) to
data_dir/selftest/ and hands back the file name and its SHA-256 as the receipt (law 1).

With seconds > 0 it waits first. Stand-down cuts that wait short and nothing is written,
which is how the manual test plan presses the kill switch in the middle of a task.
Its tier is ACT because TIER_TABLE in core/gate.py says so, not because of anything here.
"""

from __future__ import annotations

import datetime
import hashlib
from pathlib import Path

from core.gate import Gate, Plan, ToolResult
from core.killswitch import KillSwitch

NAME = "selftest.write_note"
MAX_WAIT_SECONDS = 30


def register(gate: Gate, folder: Path | str, switch: KillSwitch) -> None:
    folder = Path(folder)

    def _wait(args: dict) -> float:
        try:
            return max(0.0, min(float(args.get("seconds", 0) or 0), MAX_WAIT_SECONDS))
        except (TypeError, ValueError):
            return 0.0

    def write_note(seconds: float = 0) -> ToolResult:
        wait = _wait({"seconds": seconds})
        if wait:
            switch.sleep(wait)  # raises StoodDown on stand-down: nothing gets written
        switch.check()
        folder.mkdir(parents=True, exist_ok=True)
        now = datetime.datetime.now()
        path = folder / f"note-{now:%Y%m%d-%H%M%S-%f}.txt"
        path.write_text(f"Jarvis self-test note, written {now.isoformat(timespec='seconds')}.\n",
                        encoding="utf-8")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return ToolResult(receipt=f"{path.name} sha256 {digest[:16]}", summary="1 self-test note written")

    def describe(args: dict) -> Plan:
        wait = _wait(args)
        action = "Write a self-test note" + (f" after a {wait:.0f} s wait" if wait else "")
        return Plan(action=action, target=str(folder), data="one fixed line of text, nothing of yours")

    gate.register(NAME, write_note, describe=describe,
                  summarise_input=lambda args, tag: f"wait {_wait(args):.0f} s")
