"""Memory bench: one Jarvis-style conversation, with memory measured as it goes.

The persona and the clock as the system prompt, think: false, and the history growing turn by turn,
the way the core sends it. Memory is read by scripts/measure-memory.ps1 (commit charge, llama-server
private bytes and working set, iGPU memory) before the first call, after turn 1 and after the last turn.
The model is unloaded at the end.

    .venv\\Scripts\\python.exe scripts\\bench_memory.py [--model gemma4:12b] [--turns 10]
        [--options '{"num_batch": 128}'] [--label default]

Prints numbers and seconds only, never the replies.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

from bench_local import URL, can_think, persona_for, unload

REPO = Path(__file__).resolve().parents[1]
QUESTIONS = [
    "What's a good way to keep a houseplant alive through winter? Two sentences.",
    "Why does bread go stale? Keep it short.",
    "Give me three ideas for a quick weekday dinner.",
    "How does a heat pump work, in plain words?",
    "What should I check before a long drive?",
    "Explain compound interest with a small example.",
    "Why is the sky blue? One paragraph.",
    "What's the difference between a virus and bacteria?",
    "Suggest a short stretching routine for after sitting all day.",
    "Summarise what we've talked about so far in three bullet points.",
]


def measure(label: str) -> dict:
    out = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
         "-File", str(REPO / "scripts" / "measure-memory.ps1"), "-Label", label],
        capture_output=True, text=True, timeout=120).stdout
    vals = {}
    for line in out.splitlines():
        for part in line.split():
            if "=" in part:
                k, v = part.split("=", 1)
                vals[k] = v
    print("   " + " | ".join(out.strip().splitlines()), flush=True)
    return vals


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="gemma4:12b")
    ap.add_argument("--turns", type=int, default=10)
    ap.add_argument("--options", type=json.loads, default=None, help="Ollama options as JSON")
    ap.add_argument("--label", default="default")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    _, persona = persona_for(args.model)
    system = f"{persona.rstrip()}\n\n" + f"Current local time: {datetime.now():%A %d %B %Y, %H:%M}."
    rows = {"label": args.label, "model": args.model, "options": args.options, "turns": []}
    with httpx.Client(timeout=900) as http:
        for m in (x.get("name") for x in http.get(f"{URL}/api/ps").json().get("models", [])):
            unload(http, m)
        time.sleep(5)
        print(f"== {args.model} [{args.label}] options={args.options}", flush=True)
        rows["idle"] = measure(f"{args.label}-idle")
        think = False if can_think(http, args.model) else None
        history: list[dict] = []
        try:
            for i, q in enumerate(QUESTIONS[:args.turns], 1):
                body = {"model": args.model, "stream": False, "keep_alive": "5m",
                        "messages": [{"role": "system", "content": system}, *history,
                                     {"role": "user", "content": q}]}
                if think is not None:
                    body["think"] = think
                if args.options:
                    body["options"] = args.options
                t0 = time.perf_counter()
                r = http.post(f"{URL}/api/chat", json=body)
                r.raise_for_status()
                d = r.json()
                wall = time.perf_counter() - t0
                reply = (d.get("message") or {}).get("content") or ""
                history += [{"role": "user", "content": q}, {"role": "assistant", "content": reply}]
                turn = {"turn": i, "prompt_tokens": d.get("prompt_eval_count"),
                        "output_tokens": d.get("eval_count"), "seconds": round(wall, 2)}
                rows["turns"].append(turn)
                print(f"   turn {i}: prompt {turn['prompt_tokens']} tok, out {turn['output_tokens']} tok, "
                      f"{turn['seconds']} s", flush=True)
                if i == 1:
                    rows["loaded"] = measure(f"{args.label}-turn1")
            rows["session"] = measure(f"{args.label}-turn{len(rows['turns'])}")
            ps = http.get(f"{URL}/api/ps").json().get("models", [])
            rows["ps"] = [{k: m.get(k) for k in ("name", "size", "size_vram", "context_length")} for m in ps]
            print(f"   ollama ps: {rows['ps']}", flush=True)
        finally:
            unload(http, args.model)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
