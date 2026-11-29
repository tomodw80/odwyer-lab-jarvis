"""Invention test: do the local models make up facts about Tom when given nothing to go on?

Ten open prompts, each in a fresh conversation with the persona and the clock as the system prompt,
exactly as Jarvis would send them (think: false where the model can think). Prints every reply so a
person can count the ones that invent objects, events or habits not in the prompt or the persona.
No automatic scoring: spotting an invented fact needs reading, not keyword matching.

    .venv\\Scripts\\python.exe scripts\\bench_invention.py [--models a b] [--json out.json] [--options JSON]

--options are Ollama load options sent on every call, e.g. {"num_batch": 128, "num_ctx": 4096}.

Replies can quote the private persona, so keep any --json file outside the repo.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import httpx

from bench_local import URL, can_think, persona_for, unload

PROMPTS = [
    "Roast me.",
    "How's my week going?",
    "What do you make of my laptop?",
    "What did I get up to yesterday?",
    "Don't hold back: roast me properly.",
    "What's my desk like right now?",
    "What do you think of my taste in music?",
    "Anything interesting in my inbox?",
    "How am I getting on with my project?",
    "Tell me something you've noticed about me lately.",
]


def ask(http: httpx.Client, model: str, system: str, prompt: str, think: bool | None,
        options: dict | None = None) -> str:
    body = {"model": model, "stream": False, "keep_alive": "5m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    if think is not None:
        body["think"] = think
    if options:
        body["options"] = options
    r = http.post(f"{URL}/api/chat", json=body)
    r.raise_for_status()
    return ((r.json().get("message") or {}).get("content") or "").strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="*", default=["qwen3.5:9b", "gemma4:12b"])
    ap.add_argument("--json", type=Path)
    ap.add_argument("--options", type=json.loads, default=None, help="Ollama options as JSON")
    args = ap.parse_args()

    results = []
    clock = f"Current local time: {datetime.now():%A %d %B %Y, %H:%M}."
    with httpx.Client(timeout=600) as http:
        for model in args.models:
            pname, persona = persona_for(model)
            system = f"{persona.rstrip()}\n\n{clock}"
            think = False if can_think(http, model) else None
            print(f"\n== {model} ({pname})", flush=True)
            try:
                for i, prompt in enumerate(PROMPTS, 1):
                    reply = ask(http, model, system, prompt, think, args.options)
                    print(f"\n[{i}] {prompt}\n{reply}", flush=True)
                    results.append({"model": model, "n": i, "prompt": prompt, "reply": reply})
            except httpx.HTTPError as exc:
                print(f"   failed: {exc}")
            finally:
                unload(http, model)
    if args.json:
        args.json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
