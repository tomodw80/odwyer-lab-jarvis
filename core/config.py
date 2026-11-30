"""Load config.yaml, migrating older shapes in memory (law 13).

Version history
  1  (no config_version key) brains was a list of {name, provider, model, tier}.
  2  brains is a mapping of name -> entry; boot_brain and meter added.
  3  memory section added (embedding_model, top_k, min_score) for the notes vault.
  4  Ollama brains: host (was base_url) and options {num_gpu, num_ctx, num_batch} (num_batch was
     a top-level brain key); any brain can be switched off with enabled: false.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

CONFIG_VERSION = 4
REPO_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_DIR / "config.yaml"


class ConfigError(Exception):
    """config.yaml is missing, unreadable or breaks a project law."""


def _migrate_v1_to_v2(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    old = cfg.get("brains") or []
    brains = {}
    if isinstance(old, list):
        for entry in old:
            name = entry["name"]
            local = entry.get("tier") == "local"
            brains[name] = {
                "provider": entry.get("provider"),
                "model": entry.get("model"),
                "key_name": entry.get("key_name"),
                # Conservative: only a brain marked local may see private tags.
                "allowed_tags": ["public", "personal", "work"] if local else ["public"],
                "tools_allowed": local,
                "price_usd_per_mtok": {"in": 0, "out": 0},
            }
    cfg["brains"] = brains
    if "boot_brain" not in cfg:
        locals_ = [n for n, b in brains.items() if b.get("provider") == "ollama"]
        cfg["boot_brain"] = locals_[0] if locals_ else None
    cfg.setdefault("meter", {"usd_to_eur": 0.86})
    cfg["config_version"] = 2
    return cfg


def _migrate_v2_to_v3(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("memory", {"embedding_model": "BAAI/bge-small-en-v1.5", "top_k": 4, "min_score": 0.58})
    cfg["config_version"] = 3
    return cfg


def _migrate_v3_to_v4(cfg: dict) -> dict:
    """Ollama brains: base_url becomes host, num_batch moves into options. Models and tags are
    left exactly as Tom set them: a migration never changes which brain answers (law 3)."""
    cfg = copy.deepcopy(cfg)
    brains = cfg.get("brains")
    if isinstance(brains, dict):
        for entry in brains.values():
            if not isinstance(entry, dict) or entry.get("provider") != "ollama":
                continue
            if "base_url" in entry:
                entry["host"] = entry.pop("base_url")
            if "num_batch" in entry:
                options = entry.setdefault("options", {}) or {}
                options["num_batch"] = entry.pop("num_batch")
                entry["options"] = options
    cfg["config_version"] = 4
    return cfg


MIGRATIONS = {1: _migrate_v1_to_v2, 2: _migrate_v2_to_v3, 3: _migrate_v3_to_v4}


def migrate(cfg: dict) -> tuple[dict, int]:
    """Return (config at CONFIG_VERSION, version it started at)."""
    start = int(cfg.get("config_version", 1))
    if start > CONFIG_VERSION:
        raise ConfigError(
            f"config.yaml is version {start}, this Jarvis only understands up to {CONFIG_VERSION}."
        )
    version = start
    while version < CONFIG_VERSION:
        cfg = MIGRATIONS[version](cfg)
        version += 1
    return cfg, start


def load_config(path: Path | str | None = None) -> dict:
    """Read and migrate config.yaml. Adds '_migrated_from' when a migration ran."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise ConfigError(f"{path.name} not found. Copy config.example.yaml to config.yaml.")
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path.name} is not a YAML mapping.")
    cfg, start = migrate(raw)
    if start != CONFIG_VERSION:
        cfg["_migrated_from"] = start
    return cfg


def data_dir(cfg: dict) -> Path:
    """Resolve data_dir and refuse a path inside the repo (law 10)."""
    raw = cfg.get("data_dir")
    if not raw:
        raise ConfigError("config.yaml has no data_dir.")
    path = Path(os.path.expandvars(os.path.expanduser(str(raw)))).resolve()
    try:
        path.relative_to(REPO_DIR)
    except ValueError:
        return path
    raise ConfigError("data_dir must be outside the repo (law 10).")
