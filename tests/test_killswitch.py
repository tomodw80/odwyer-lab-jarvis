"""Kill switch tests (law 6). The timing tests use real threads and a real clock.

The hotkey tests register the real Ctrl+Alt+Esc and press it with synthetic input. They skip
if the hotkey is taken (Jarvis already running) or JARVIS_NO_INPUT_TESTS=1 is set.
"""

import ctypes
import os
import sys
import threading
import time

import pytest

from core.audit import AuditLog
from core.brains import Receipt, load_shelf, LiveStatus
from core.config import REPO_DIR
from core.killswitch import (
    HOTKEY_LABEL, HotkeyListener, KillSwitch, StoodDown, heard, key_input, release_all_input, send_inputs,
)
from core.meter import Meter
from core.router import Router

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows input APIs")
no_input = pytest.mark.skipif(os.environ.get("JARVIS_NO_INPUT_TESTS") == "1", reason="JARVIS_NO_INPUT_TESTS=1")


class FakeReleaser:
    def __init__(self):
        self.calls = []

    def __call__(self, skip=frozenset()):
        self.calls.append(set(skip))
        return 3


def trip_after(switch, seconds, **kw):
    t = threading.Timer(seconds, lambda: switch.stand_down("test", **kw))
    t.start()
    return t


# ---------------------------------------------------------------- the 30-second dummy task


def test_cooperative_30s_task_stops_in_under_a_second():
    switch = KillSwitch(releaser=FakeReleaser())
    trip_after(switch, 0.2)
    started = time.perf_counter()
    with pytest.raises(StoodDown):
        switch.run(lambda: switch.sleep(30), name="dummy")
    assert time.perf_counter() - started < 1.0


def test_busy_30s_task_that_never_checks_is_stopped_and_its_thread_ends():
    switch = KillSwitch(releaser=FakeReleaser())
    worker = {}

    def busy():
        worker["thread"] = threading.current_thread()
        end = time.perf_counter() + 30
        n = 0
        while time.perf_counter() < end:
            n += 1
        return n

    trip_after(switch, 0.2)
    started = time.perf_counter()
    with pytest.raises(StoodDown):
        switch.run(busy, name="busy")
    assert time.perf_counter() - started < 1.0
    worker["thread"].join(1.0)
    assert not worker["thread"].is_alive(), "the worker kept running after stand-down"


def test_task_stuck_in_a_c_call_still_releases_the_caller():
    # time.sleep can't be interrupted from Python; the caller must still be let go at once.
    switch = KillSwitch(releaser=FakeReleaser())
    cancelled = threading.Event()
    trip_after(switch, 0.2)
    started = time.perf_counter()
    with pytest.raises(StoodDown):
        switch.run(lambda: time.sleep(30), name="stuck", on_cancel=cancelled.set)
    assert time.perf_counter() - started < 1.0
    assert cancelled.is_set()


def test_many_tasks_at_once_all_stop():
    switch = KillSwitch(releaser=FakeReleaser())
    results = []

    def runner():
        try:
            switch.run(lambda: switch.sleep(30))
            results.append("finished")
        except StoodDown:
            results.append("stopped")

    threads = [threading.Thread(target=runner) for _ in range(8)]
    for t in threads:
        t.start()
    time.sleep(0.2)
    report = switch.stand_down("test")
    for t in threads:
        t.join(1.0)
    assert results == ["stopped"] * 8 and report.tasks_cancelled == 8


def test_stand_down_with_a_busy_main_thread():
    """The core is hogging the CPU in pure Python; a stand-down from another thread still lands."""
    switch = KillSwitch(releaser=FakeReleaser())
    trip_after(switch, 0.2)
    started = time.perf_counter()
    while not switch.stopped and time.perf_counter() - started < 5:
        sum(range(1000))
    assert switch.stopped and time.perf_counter() - started < 1.0


# ---------------------------------------------------------------- blocking and resuming


def test_new_work_is_blocked_until_resume():
    switch = KillSwitch(releaser=FakeReleaser())
    switch.stand_down("test")
    with pytest.raises(StoodDown):
        switch.run(lambda: "should not run")
    with pytest.raises(StoodDown):
        switch.check()
    switch.resume()
    assert switch.run(lambda: "ran") == "ran"


def test_stand_down_never_raises_even_if_everything_breaks():
    def bad_releaser(skip=frozenset()):
        raise OSError("no desktop")

    class BrokenAudit:
        def write(self, *a, **k):
            raise OSError("disk gone")

    switch = KillSwitch(releaser=bad_releaser, audit=BrokenAudit())
    switch.on_stand_down(lambda: 1 / 0)
    report = switch.stand_down("test")
    assert switch.stopped and len(report.errors) == 2


def test_stand_down_runs_callbacks_and_releases_input():
    rel = FakeReleaser()
    switch = KillSwitch(releaser=rel)
    hits = []
    switch.on_stand_down(lambda: hits.append("skills ended"))
    report = switch.stand_down("test")
    assert hits == ["skills ended"] and rel.calls == [set()] and report.inputs_released == 3


def test_hotkey_stand_down_leaves_toms_own_fingers_alone():
    rel = FakeReleaser()
    KillSwitch(releaser=rel).stand_down("hotkey", source="hotkey")
    assert {0x11, 0x12, 0x1B} <= rel.calls[0]  # Ctrl, Alt, Esc: Tom is holding them


def test_stand_down_is_audited(tmp_path):
    audit = AuditLog(tmp_path)
    switch = KillSwitch(releaser=FakeReleaser(), audit=audit)
    switch.stand_down("test", source="voice")
    switch.resume()
    lines = [r for p in tmp_path.glob("*.jsonl") for r in audit.read_day(
        __import__("datetime").date.fromisoformat(p.stem))]
    assert [(r["kind"], r["action"]) for r in lines] == [("killswitch", "stand_down"), ("killswitch", "resume")]


@pytest.mark.parametrize("text, want", [
    ("Jarvis, stand down", "stand_down"),
    ("jarvis stand down now!", "stand_down"),
    ("STAND DOWN", "stand_down"),
    ("resume", "resume"),
    ("Jarvis, resume.", "resume"),
    ("please resume sending the emails", None),  # resume must be the whole message
    ("what's my resume look like", None),
    ("hello", None),
])
def test_heard(text, want):
    assert heard(text) == want


# ---------------------------------------------------------------- brain call in flight


def test_brain_call_in_flight_is_cancelled(tmp_path):
    import yaml

    cfg = yaml.safe_load((REPO_DIR / "config.example.yaml").read_text(encoding="utf-8"))
    shelf = load_shelf(cfg)
    switch = KillSwitch(releaser=FakeReleaser())
    audit = AuditLog(tmp_path / "audit")

    def slow_sender(brain, messages, **kw):
        time.sleep(30)  # a network call that won't come back
        return Receipt("late", brain.name, "m", 1, 1, 0, 0, 30)

    router = Router(shelf, {n: LiveStatus(ok=True) for n in shelf.brains}, Meter(tmp_path / "m.json", 10),
                    sender=slow_sender, audit=audit, switch=switch)
    trip_after(switch, 0.2)
    started = time.perf_counter()
    ans = router.ask("hello", "personal")
    assert time.perf_counter() - started < 1.0
    assert ans.receipt is None and "stand down" in ans.refusal
    assert "brain's answer" in ans.refusal and "local's" not in ans.refusal
    line = audit.read_day(__import__("datetime").date.today())[-1]
    assert line["kind"] == "brain" and line["result"] == "cancelled" and line["model"] is None


# ---------------------------------------------------------------- real Windows input


@windows_only
@no_input
def test_held_key_is_released():
    VK_F24 = 0x87  # no keyboard has it, so holding it down affects nothing
    user32 = ctypes.windll.user32
    assert send_inputs([key_input(VK_F24, up=False)]) == 1
    try:
        assert user32.GetAsyncKeyState(VK_F24) & 0x8000
        assert release_all_input() >= 1
        assert not user32.GetAsyncKeyState(VK_F24) & 0x8000
    finally:
        send_inputs([key_input(VK_F24, up=True)])


@windows_only
@no_input
def test_real_hotkey_stops_a_task_while_jarvis_is_not_focused():
    switch = KillSwitch(releaser=FakeReleaser())
    listener = HotkeyListener(switch)
    if not listener.start():
        pytest.skip(f"{HOTKEY_LABEL} not available: {listener.error}")
    try:
        def press():
            time.sleep(0.2)
            down = [key_input(0x11, False), key_input(0x12, False), key_input(0x1B, False)]
            up = [key_input(0x1B, True), key_input(0x12, True), key_input(0x11, True)]
            send_inputs(down)
            send_inputs(up)

        threading.Thread(target=press).start()
        started = time.perf_counter()
        with pytest.raises(StoodDown):
            switch.run(lambda: switch.sleep(30), name="dummy")
        assert time.perf_counter() - started < 1.0
        assert listener.presses == 1
    finally:
        listener.stop()
    assert not listener.registered


@windows_only
def test_hotkey_reports_when_taken():
    a = HotkeyListener(KillSwitch(releaser=FakeReleaser()))
    if not a.start():
        pytest.skip(f"{HOTKEY_LABEL} not available: {a.error}")
    try:
        b = HotkeyListener(KillSwitch(releaser=FakeReleaser()))
        assert not b.start() and "already taken" in b.error
    finally:
        a.stop()
