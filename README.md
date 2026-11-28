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
