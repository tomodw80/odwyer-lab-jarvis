# Jarvis

A desktop assistant for Windows 11, built with Python 3.12 and PySide6.

Jarvis connects to multiple AI backends (cloud and local) to help with everyday tasks while keeping private and work data under strict local-only rules.

## Status

**Phase 1 (foundation)** - in progress. Core architecture, config, preflight, privacy rules.

Planned skills (not yet built): email, calendar, file search, web research, drafting.

## Features

- **Multi-brain architecture** - route prompts to the right model (Anthropic Claude, local Ollama, etc.) based on privacy tier and task.
- **MCP-based skills** - each capability is a self-contained MCP server under `skills/`.
- **Privacy by design** - work content never leaves the machine. Personal data stays local unless you explicitly allow a named cloud brain.
- **Audit log** - every tool call is logged with time, tier, inputs summary, and result.
- **Spend control** - configurable monthly limit for cloud API usage.

## Requirements

- Windows 11
- Python 3.12
- Ollama (for local models)

## Installation

```bash
# Clone the repo
git clone https://github.com/tomodw80/odwyer-lab-jarvis.git
cd odwyer-lab-jarvis

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -e ".[dev]"

# Copy config template and customise
copy config.example.yaml config.yaml

# Copy persona template and customise
copy core\persona.example.md core\persona.md

# Store your Anthropic API key
powershell -ExecutionPolicy Bypass -File scripts\set-secret.ps1 -Name anthropic

# Install pre-commit hooks (gitleaks secret scanning)
pre-commit install
```

## Preflight

Run preflight checks to verify your setup:

```bash
python preflight.py
```

This checks: Python version, config loading, data directory, secret scanning, Ollama availability, and API key status.

## Performance on Intel laptops

On an Intel Core Ultra laptop (Arc iGPU, 16 GB shared RAM), Ollama runs on the CPU by default.
Two user environment variables put the model on the integrated GPU instead, through Vulkan:

```powershell
setx OLLAMA_VULKAN 1        # use the Vulkan backend
setx OLLAMA_IGPU_ENABLE 1   # allow an integrated GPU (Ollama skips iGPUs otherwise)
```

Quit Ollama from the tray and start it again so it picks them up. Its server log should show
`library=Vulkan ... type=iGPU`, and `scripts\bench_local.py` should report `100% GPU`.

Measured with `scripts\bench_local.py` (Core Ultra 5 125H, Vulkan on, ~740-token persona,
`think: false`, 8K context):

| | qwen3.5:9b | gemma4:12b |
|---|---|---|
| Cold load | 32 s | 59 s |
| First reply (load + persona + answer) | 41 s | 81 s |
| Same question again (persona cached) | 2.9 s | 5.9 s |
| New short question | 6.8 s | 10.3 s |
| Reading the persona, new question | 3.6 s (207 tok/s) | 7.1 s (105 tok/s) |
| Writing speed | ~9 tok/s | ~5.5 tok/s |
| ~300-word answer | 50 s (403 tok) | 59 s (280 tok) |

Writing speed is the bottleneck for long answers. Keep spoken replies short.

**Why gemma4 re-reads the prompt, and `num_batch: 128`.** gemma4 uses sliding-window attention, so
Ollama's llama-server can't rewind its cache to any token. It can only go back to saved checkpoints,
and it saves those at two places: one batch (`num_batch`, 512 by default) before the end of the
prompt, and 4 tokens before the end. A new question always differs after the last one, so with 512
the cache restarts at token ~285 of ~800, and each new question re-reads ~513 tokens (~8 s). With
`num_batch: 128` (set on the local brain) it restarts at ~669 and re-reads ~130 tokens (~3.5 s).
The first question after a load gets slower, ~13-16 s to read the prompt instead of ~11 s. 64
won't load (gemma4's image encoder needs more), and 128 caps each image at 128 tokens, so revisit
it when Jarvis starts sending images. The persona ends at token ~695, ahead of the clock, the
brain line and the question. With `num_batch: 128`, its length only changes the first question:
about 1.6-2 s per 100 tokens.

**The local brain is `gemma4:12b`, with `qwen3.5:4b` as the fallback** (decided 2026-11-28, after
`bench_tools.py` and `bench_invention.py`). It is slower than qwen3.5:9b, as the table shows, but it
is the brain that answers. When gemma doesn't fit in memory, Ollama says so and Jarvis answers with
qwen3.5:4b, and the reply's badge shows that it did. Preflight fails if either model is missing
from `ollama list`.

qwen3.5:9b with thinking on was not tested for invention: its 21-32 s replies are too slow for
voice, whatever it would score.

## Project Structure

```
core/        Core logic - persona, routing, audit
app/         PySide6 desktop application
skills/      MCP skill servers (one per capability)
tests/       Test suite
scripts/     Setup and maintenance scripts
```

## License

Private - not yet licensed for distribution.
