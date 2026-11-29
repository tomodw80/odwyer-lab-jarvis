"""Tool-calling check: can each local model call a tool correctly, with the right arguments?

One fake tool (set_timer, never executed) and three requests that should use it, each in a fresh
conversation with the persona and the clock as the system prompt. Scored automatically: right tool,
right number of seconds, a label that names the thing. A fourth request that needs no tool checks
the model doesn't call it anyway.

    .venv\\Scripts\\python.exe scripts\\bench_tools.py [--models a b] [--think] [--options JSON]

By default thinking is off, as Jarvis sends it; --think turns it on for models that can think.

Nothing runs: the tool call is read from the reply and compared, then thrown away.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime

import httpx

from bench_local import URL, can_think, persona_for, unload

TOOL = {
    "type": "function",
    "function": {
        "name": "set_timer",
        "description": "Start a countdown timer on Tom's laptop. It rings when it reaches zero.",
        "parameters": {
            "type": "object",
            "properties": {
                "seconds": {"type": "integer", "description": "Length of the timer in whole seconds."},
                "label": {"type": "string", "description": "Short name shown when the timer rings."},
            },
            "required": ["seconds", "label"],
        },
    },
}

# (request, expected seconds or None for "no tool call", a word the label should contain)
CASES = [
    ("Set a timer for 10 minutes for the pasta.", 600, "pasta"),
    ("Remind me in half an hour to ring the garage.", 1800, "garage"),
    ("Give me an hour and a quarter on the clock for the roast.", 4500, "roast"),
    ("What's the capital of France?", None, None),
]


def check(http: httpx.Client, model: str, system: str, think: bool | None, case,
          options: dict | None = None) -> dict:
    request, want_s, want_word = case
    body = {"model": model, "stream": False, "keep_alive": "5m", "tools": [TOOL],
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": request}]}
    if think is not None:
        body["think"] = think
    if options:
        body["options"] = options
    t0 = time.perf_counter()
    r = http.post(f"{URL}/api/chat", json=body)
    r.raise_for_status()
    secs = round(time.perf_counter() - t0, 1)
    msg = r.json().get("message") or {}
    calls = msg.get("tool_calls") or []
    got = [(c.get("function") or {}) for c in calls]
    if want_s is None:
        ok, why = (not got), ("no call, as wanted" if not got else "called a tool it didn't need")
    elif len(got) != 1:
        ok, why = False, f"{len(got)} tool calls"
    else:
        fn = got[0]
        a = fn.get("arguments") or {}
        if isinstance(a, str):
            a = json.loads(a)
        seconds_ok = isinstance(a.get("seconds"), int) and a["seconds"] == want_s
        label_ok = want_word in str(a.get("label", "")).lower()
        ok = fn.get("name") == "set_timer" and seconds_ok and label_ok
        why = "right tool and arguments" if ok else (
            f"name={fn.get('name')} seconds={a.get('seconds')!r} (want {want_s}) label={a.get('label')!r}")
    return {"request": request, "ok": ok, "why": why, "secs": secs,
            "calls": got, "text": (msg.get("content") or "").strip()[:120].replace("\n", " ")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="*", default=["qwen3.5:9b", "gemma4:12b"])
    ap.add_argument("--think", action="store_true", help="let models that can think, think")
    ap.add_argument("--options", type=json.loads, default=None, help="Ollama options as JSON")
    args = ap.parse_args()

    clock = f"Current local time: {datetime.now():%A %d %B %Y, %H:%M}."
    with httpx.Client(timeout=600) as http:
        for model in args.models:
            pname, persona = persona_for(model)
            system = f"{persona.rstrip()}\n\n{clock}"
            think = args.think if can_think(http, model) else None
            print(f"\n== {model} ({pname}) think={think}", flush=True)
            score = 0
            try:
                for case in CASES:
                    res = check(http, model, system, think, case, args.options)
                    score += res["ok"]
                    print(f"   [{'PASS' if res['ok'] else 'FAIL'}] {res['request']}  ({res['secs']}s)")
                    print(f"          {res['why']}; calls={json.dumps(res['calls'])}")
                    if res["text"]:
                        print(f"          said: {res['text']}")
            except httpx.HTTPError as exc:
                print(f"   failed: {exc}")
            finally:
                unload(http, model)
            print(f"   score {score}/{len(CASES)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
