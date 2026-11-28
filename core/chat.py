"""Test harness: ask one brain one question and print the receipt.

    python -m core.chat --brain local "your question"
    python -m core.chat --brain cloud_fast --tag public "your question"
    python -m core.chat "use the smart brain: what is 2+2?" --tag public

--tag defaults to personal, which keeps the question on this machine.
"""

from __future__ import annotations

import argparse
import sys

from core.audit import AuditLog
from core.brains import TAGS, load_shelf, verify_shelf
from core.config import ConfigError, data_dir, load_config
from core.meter import Meter, MeterError
from core.router import Router


def format_receipt(rc, meter: Meter) -> str:
    try:
        month = f"EUR {meter.spent():.4f} of EUR {meter.limit_eur:.2f} limit"
    except MeterError as exc:
        month = str(exc)
    return "\n".join(
        [
            "--- receipt ---",
            f"brain:   {rc.brain}",
            f"model:   {rc.model}  (read from the reply)",
            f"tokens:  {rc.tokens_in} in / {rc.tokens_out} out",
            f"cost:    ~EUR {rc.cost_eur:.6f}  (USD {rc.cost_usd:.6f}, estimate)",
            f"time:    {rc.seconds:.2f} s",
            f"stop:    {rc.stop_reason or '-'}",
            f"month:   {month}",
        ]
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m core.chat", description="Ask a Jarvis brain one question.")
    p.add_argument("question")
    p.add_argument("--brain", help="brain name from config.yaml (default: boot_brain)")
    p.add_argument("--tag", choices=TAGS, default="personal", help="privacy tag (default: personal)")
    args = p.parse_args(argv)

    try:
        cfg = load_config()
        shelf = load_shelf(cfg)
        meter = Meter(data_dir(cfg) / "meter.json", cfg.get("monthly_spend_limit_eur", 0))
        audit = AuditLog(data_dir(cfg) / "audit")
    except ConfigError as exc:
        print(f"Config problem: {exc}")
        return 2

    statuses = verify_shelf(shelf)
    for name, st in statuses.items():
        if not st.ok:
            print(f"[shelf] {name} unavailable: {st.reason}")
    if not statuses[shelf.boot_brain].ok:
        print(f"Stopping: the boot brain '{shelf.boot_brain}' is unavailable. What should I use?")
        return 3

    answer = Router(shelf, statuses, meter, audit=audit).ask(args.question, args.tag, explicit=args.brain)
    for note in answer.notes:
        print(f"[note] {note}")
    if answer.refusal:
        print(answer.refusal)
        return 1
    print(answer.receipt.text.strip())
    if answer.warning:
        print(f"[WARNING] {answer.warning}")
    print()
    print(format_receipt(answer.receipt, meter))
    return 0


if __name__ == "__main__":
    # The console may not be UTF-8 on Windows; don't crash on a curly quote in a reply.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    sys.exit(main())
