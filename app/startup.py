"""Start with Windows: a per-user shortcut in the Startup folder. Off unless Tom turns it on.

The shortcut's existence is the setting, so there's nothing in config.yaml to drift out of
step. Turning it off removes exactly that one file, Jarvis.lnk, and nothing else.
Shortcuts are made by Windows PowerShell's WScript.Shell; paths go in through environment
variables, never pasted into the script, so no path can break the quoting.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from core.config import REPO_DIR

SHORTCUT_NAME = "Jarvis.lnk"

_MAKE = (
    "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:JARVIS_LNK); "
    "$s.TargetPath = $env:JARVIS_TARGET; $s.Arguments = $env:JARVIS_ARGS; "
    "$s.WorkingDirectory = $env:JARVIS_WORKDIR; $s.Description = 'Jarvis desktop assistant'; "
    "$s.Save()"
)
_READ = "(New-Object -ComObject WScript.Shell).CreateShortcut($env:JARVIS_LNK).TargetPath"


def startup_folder() -> Path:
    return Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def shortcut_path(folder: Path | None = None) -> Path:
    return Path(folder or startup_folder()) / SHORTCUT_NAME


def launcher() -> tuple[str, str, str]:
    """(target, arguments, working folder): the venv's pythonw.exe running the app, no console."""
    exe = Path(sys.executable)
    windowless = exe.with_name("pythonw.exe")
    return str(windowless if windowless.exists() else exe), "-m app", str(REPO_DIR)


def _powershell(script: str, env_extra: dict) -> subprocess.CompletedProcess:
    env = dict(os.environ, **env_extra)
    return subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
        env=env, capture_output=True, text=True, timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def is_enabled(folder: Path | None = None) -> bool:
    return shortcut_path(folder).exists()


def enable(folder: Path | None = None) -> Path:
    path = shortcut_path(folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    target, args, workdir = launcher()
    r = _powershell(_MAKE, {"JARVIS_LNK": str(path), "JARVIS_TARGET": target,
                            "JARVIS_ARGS": args, "JARVIS_WORKDIR": workdir})
    if r.returncode != 0 or not path.exists():
        raise OSError(f"couldn't create the startup shortcut ({(r.stderr or '').strip()[:200]})")
    return path


def disable(folder: Path | None = None) -> bool:
    """Remove Jarvis.lnk if it's there. Returns True if a shortcut was removed."""
    path = shortcut_path(folder)
    if path.exists():
        path.unlink()
        return True
    return False


def read_target(folder: Path | None = None) -> str:
    r = _powershell(_READ, {"JARVIS_LNK": str(shortcut_path(folder))})
    return (r.stdout or "").strip()
