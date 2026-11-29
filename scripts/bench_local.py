"""Benchmark the local Ollama models the way Jarvis calls them.

For each model: four /api/chat calls with the persona as the system prompt
(question A, question A again, question B, then a ~300-word answer to time writing speed),
timed from Ollama's own reply fields,
plus where the model ran (CPU/GPU split from /api/ps). Each model is unloaded afterwards.

    .venv\\Scripts\\python.exe scripts\\bench_local.py [--models a b] [--label cpu] [--json out.json] [--options JSON]

--options are Ollama load options sent on every call, e.g. {"num_batch": 128, "num_ctx": 4096}.

Ollama counts cached tokens in prompt_eval_count, so "reused" is judged from prompt time:
a call that spent under a third of call 1's prompt seconds reused the cached persona.

Nothing here is logged or kept beyond the optional JSON file (timings and short answers only).
Uncensored / third-party models get the clean persona.example.md, never the private one (law 7).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:11434"
TALK_ONLY_PREFIXES = ("dolphin",)  # uncensored: talk-only, no private persona (law 7)

QUESTIONS = [
    ("What is the capital of France? Answer in one sentence.", ("paris",)),
    ("What is the capital of France? Answer in one sentence.", ("paris",)),
    ("Name the three primary colours of paint, in one line.", ("red", "blue", "yellow")),
    # Long answer: output tokens dominate, so this call measures writing speed.
    ("Write about 300 words on how a fridge keeps food cold. Plain prose, no lists.", ("heat",)),
]


def persona_for(model: str) -> tuple[str, str]:
    private = REPO / "core" / "persona.md"
    example = REPO / "core" / "persona.example.md"
    talk_only = model.lower().startswith(TALK_ONLY_PREFIXES)
    path = example if talk_only or not private.exists() else private
    return path.name, path.read_text(encoding="utf-8")


def local_models(http: httpx.Client) -> list[str]:
    return sorted(m["name"] for m in http.get(f"{URL}/api/tags").json()["models"])


def can_think(http: httpx.Client, model: str) -> bool:
    caps = http.post(f"{URL}/api/show", json={"model": model}).json().get("capabilities") or []
    return "thinking" in caps


def where(http: httpx.Client, model: str) -> str:
    for m in http.get(f"{URL}/api/ps").json().get("models", []):
        if m.get("name") == model or m.get("model") == model:
            size, vram = m.get("size") or 0, m.get("size_vram") or 0
            if not size:
                return "?"
            gpu = round(100 * vram / size)
            return "100% CPU" if gpu == 0 else "100% GPU" if gpu == 100 else f"{100 - gpu}% CPU / {gpu}% GPU"
    return "not loaded"


def unload(http: httpx.Client, model: str) -> None:
    http.post(f"{URL}/api/generate", json={"model": model, "keep_alive": 0})


def bench(http: httpx.Client, model: str, system: str, options: dict | None = None) -> list[dict]:
    think = False if can_think(http, model) else None  # Jarvis sends think: false for its local brain
    rows = []
    for i, (q, expect) in enumerate(QUESTIONS, 1):
        body = {"model": model, "stream": False, "keep_alive": "5m",
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": q}]}
        if think is not None:
            body["think"] = think
        if options:
            body["options"] = options
        r = http.post(f"{URL}/api/chat", json=body)
        r.raise_for_status()
        d = r.json()
        ns = 1e9
        pe, pd = d.get("prompt_eval_count", 0), d.get("prompt_eval_duration", 0)
        ec, ed = d.get("eval_count", 0), d.get("eval_duration", 0)
        answer = (d.get("message") or {}).get("content", "").strip()
        rows.append({
            "model": d.get("model", model), "call": i,
            "prompt_tokens": pe,
            "prompt_tps": round(pe / (pd / ns), 1) if pd else None,
            "prompt_s": round(pd / ns, 2),
            "output_tokens": ec,
            "output_tps": round(ec / (ed / ns), 1) if ed else None,
            "load_s": round(d.get("load_duration", 0) / ns, 2),
            "total_s": round(d.get("total_duration", 0) / ns, 2),
            "sane": all(w in answer.lower() for w in expect),
            "answer": answer[:160].replace("\n", " "),
        })
        if i == 1:
            placement = where(http, model)
    for row in rows:
        row["where"] = placement
        row["reused"] = row["call"] > 1 and row["prompt_s"] < rows[0]["prompt_s"] / 3
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--label", default="default")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--options", type=json.loads, default=None, help="Ollama options as JSON")
    args = ap.parse_args()

    results = []
    with httpx.Client(timeout=600) as http:
        try:
            models = args.models or local_models(http)
        except httpx.HTTPError as exc:
            print(f"Ollama isn't answering at {URL} ({type(exc).__name__}).")
            return 1
        for m in (x.get("name") for x in http.get(f"{URL}/api/ps").json().get("models", [])):
            unload(http, m)  # start each run cold and alone, so models don't share memory
        clock = f"Current local time: {datetime.now():%A %d %B %Y, %H:%M}."
        for model in models:
            pname, persona = persona_for(model)
            system = f"{persona.rstrip()}\n\n{clock}"
            print(f"\n== {model} ({pname}) [{args.label}]", flush=True)
            try:
                rows = bench(http, model, system, args.options)
            except httpx.HTTPError as exc:
                print(f"   failed: {exc}")
                continue
            finally:
                unload(http, model)
            for r in rows:
                r.update(label=args.label, persona=pname)
                print(f"   call {r['call']}: prompt {r['prompt_tokens']} tok @ {r['prompt_tps']} t/s ({r['prompt_s']}s), "
                      f"out {r['output_tokens']} tok @ {r['output_tps']} t/s, total {r['total_s']}s "
                      f"(load {r['load_s']}s), {r['where']}, reused={r['reused']}, sane={r['sane']}")
                print(f"           {r['answer']}")
            results.extend(rows)
    if args.json:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
