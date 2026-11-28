"""Monthly spend meter, kept in data_dir/meter.json.

Shape: {"months": {"2026-11": {"eur": 0.0123, "calls": 4, "by_brain": {"cloud_fast": 0.0123}}}}
Only counts and money: no content, no prompts (law 10).
"""

from __future__ import annotations

import datetime
import json
import os
import tempfile
from pathlib import Path


class MeterError(Exception):
    """meter.json exists but can't be read. Cloud calls are refused until it's fixed."""


def month_key(now: datetime.date | None = None) -> str:
    now = now or datetime.date.today()
    return f"{now.year:04d}-{now.month:02d}"


class Meter:
    def __init__(self, path: Path | str, limit_eur: float):
        self.path = Path(path)
        self.limit_eur = float(limit_eur)

    def _read(self) -> dict:
        if not self.path.exists():
            return {"months": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data.get("months"), dict):
                raise ValueError("no months")
            return data
        except (ValueError, OSError, AttributeError) as exc:
            raise MeterError(f"{self.path.name} is unreadable ({type(exc).__name__}).")

    def spent(self, now: datetime.date | None = None) -> float:
        return float(self._read()["months"].get(month_key(now), {}).get("eur", 0.0))

    def over_limit(self, now: datetime.date | None = None) -> bool:
        return self.spent(now) >= self.limit_eur

    def add(self, eur: float, brain: str, now: datetime.date | None = None) -> float:
        """Record a call's cost. Returns the new month total."""
        data = self._read()
        month = data["months"].setdefault(month_key(now), {"eur": 0.0, "calls": 0, "by_brain": {}})
        month["eur"] = round(month["eur"] + eur, 8)
        month["calls"] += 1
        month["by_brain"][brain] = round(month["by_brain"].get(brain, 0.0) + eur, 8)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp file then swap, so a crash never leaves half a meter.
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".meter-", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, self.path)
        return month["eur"]
