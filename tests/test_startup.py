"""Start with Windows: the shortcut goes in, points at the app, and comes out cleanly.
Uses a temp folder, never the real Startup folder."""

import sys

import pytest

from app import startup

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows shortcuts")


def test_off_by_default(tmp_path):
    assert not startup.is_enabled(tmp_path)


def test_enable_then_disable(tmp_path):
    other = tmp_path / "SomethingElse.lnk"
    other.write_text("not ours")
    path = startup.enable(tmp_path)
    assert path.name == "Jarvis.lnk" and startup.is_enabled(tmp_path)
    assert startup.read_target(tmp_path).lower().endswith(("pythonw.exe", "python.exe"))
    assert startup.disable(tmp_path) is True
    assert not startup.is_enabled(tmp_path) and not path.exists()
    assert other.exists()  # only our own shortcut is ever removed
    assert startup.disable(tmp_path) is False  # switching off twice is fine


def test_real_startup_folder_is_per_user():
    assert "AppData" in str(startup.startup_folder()) and "Startup" in str(startup.startup_folder())
