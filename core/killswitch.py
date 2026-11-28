"""The kill switch (law 6): Ctrl+Alt+Esc or "Jarvis, stand down" stops everything at once.

stand_down() does four things, and works the same from any thread and in any state:
  1. flips the switch, so new tool calls are refused until Tom says "resume"
  2. cancels every task running under the switch (tool calls and brain calls). The waiting caller
     gets StoodDown straight away, and the worker thread gets StoodDown raised inside it as well
  3. runs the stand-down callbacks (the gate drops pending approvals, skill processes are ended)
  4. lets go of any key or mouse button that is still held down

The hotkey listener runs on its own thread with its own Windows message loop, so it still
works when Jarvis isn't the focused window and when the core is busy.

    from core.killswitch import SWITCH, stand_down, resume
    SWITCH.run(some_function, arg)      # cancellable; raises StoodDown on stand-down
    SWITCH.sleep(5)                     # a wait that stand-down cuts short
"""

from __future__ import annotations

import ctypes
import itertools
import re
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass

HOTKEY_LABEL = "Ctrl+Alt+Esc"
MOD_ALT, MOD_CONTROL, MOD_NOREPEAT = 0x0001, 0x0002, 0x4000
VK_ESCAPE = 0x1B
WM_HOTKEY, WM_QUIT = 0x0312, 0x0012
ERROR_HOTKEY_ALREADY_REGISTERED = 1409
# Keys Tom is physically holding when he presses the hotkey. He lets go of them himself.
_HOTKEY_KEYS = {0x11, 0xA2, 0xA3, 0x12, 0xA4, 0xA5, VK_ESCAPE}
_JARVIS_INPUT_TAG = 0x4A525653  # "JRVS" in dwExtraInfo, marks input Jarvis synthesised

_STAND_DOWN = re.compile(r"\bstand\s*down\b", re.I)
_RESUME = re.compile(r"^\W*(?:jarvis\W+)?resume\W*$", re.I)


class StoodDown(Exception):
    """Raised inside cancelled work, and to callers whose work was cancelled."""


def heard(text: str) -> str | None:
    """What Tom's own words ask of the switch: "stand_down", "resume" or None.

    Only ever call this on Tom's typed or spoken input, never on data (law 4).
    Stand down is loose on purpose (a false alarm only stops things); resume is strict:
    the whole message must be "resume" or "Jarvis, resume".
    """
    text = text or ""
    if _STAND_DOWN.search(text):
        return "stand_down"
    if _RESUME.match(text):
        return "resume"
    return None


@dataclass
class StandDownReport:
    tasks_cancelled: int
    callbacks_run: int
    inputs_released: int
    seconds: float
    errors: list[str]


class _Task:
    __slots__ = ("name", "on_cancel", "thread_id", "done", "cancelled", "finished", "result", "error")

    def __init__(self, name, on_cancel):
        self.name = name
        self.on_cancel = on_cancel
        self.thread_id = None
        self.done = threading.Event()
        self.cancelled = False
        self.finished = False
        self.result = None
        self.error = None


def _raise_in_thread(thread_id: int) -> bool:
    """Ask Python to raise StoodDown in another thread at its next bytecode."""
    set_exc = ctypes.pythonapi.PyThreadState_SetAsyncExc
    set_exc.argtypes = (ctypes.c_ulong, ctypes.py_object)
    set_exc.restype = ctypes.c_int
    return set_exc(thread_id, StoodDown) == 1


# ---------------------------------------------------------------- releasing held input (Windows)

if sys.platform == "win32":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]

    class _INPUTUNION(ctypes.Union):
        _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]

    class _INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]

    _user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int)
    _user32.SendInput.restype = wintypes.UINT
    _user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
    _user32.GetAsyncKeyState.restype = ctypes.c_short
    _user32.RegisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT)
    _user32.RegisterHotKey.restype = wintypes.BOOL
    _user32.UnregisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int)
    _user32.UnregisterHotKey.restype = wintypes.BOOL
    _user32.GetMessageW.argtypes = (ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT)
    _user32.GetMessageW.restype = ctypes.c_int
    _user32.PostThreadMessageW.argtypes = (wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
    _user32.PostThreadMessageW.restype = wintypes.BOOL

INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
KEYEVENTF_KEYUP = 0x0002
# vk -> (mouse "up" flag, mouseData)
_MOUSE_UP = {0x01: (0x0004, 0), 0x02: (0x0010, 0), 0x04: (0x0040, 0), 0x05: (0x0100, 1), 0x06: (0x0100, 2)}


def key_input(vk: int, up: bool) -> "_INPUT":
    inp = _INPUT(type=INPUT_KEYBOARD)
    inp.u.ki = _KEYBDINPUT(wVk=vk, wScan=0, dwFlags=KEYEVENTF_KEYUP if up else 0, time=0,
                           dwExtraInfo=_JARVIS_INPUT_TAG)
    return inp


def send_inputs(inputs: list) -> int:
    if not inputs:
        return 0
    arr = (_INPUT * len(inputs))(*inputs)
    return _user32.SendInput(len(inputs), arr, ctypes.sizeof(_INPUT))


def release_all_input(skip: set[int] = frozenset()) -> int:
    """Send an "up" for every key and mouse button Windows reports as held. Returns how many."""
    if sys.platform != "win32":
        return 0
    inputs = []
    for vk in range(1, 255):
        if vk == 0x03 or vk in skip:  # 0x03 is Ctrl+Break, not a key you hold
            continue
        if not (_user32.GetAsyncKeyState(vk) & 0x8000):
            continue
        if vk in _MOUSE_UP:
            flag, data = _MOUSE_UP[vk]
            inp = _INPUT(type=INPUT_MOUSE)
            inp.u.mi = _MOUSEINPUT(dx=0, dy=0, mouseData=data, dwFlags=flag, time=0,
                                   dwExtraInfo=_JARVIS_INPUT_TAG)
        else:
            inp = key_input(vk, up=True)
        inputs.append(inp)
    send_inputs(inputs)
    return len(inputs)


# ---------------------------------------------------------------- the switch


class KillSwitch:
    def __init__(self, releaser=release_all_input, audit=None):
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._tasks: dict[int, _Task] = {}
        self._ids = itertools.count(1)
        self._callbacks: list = []
        self.releaser = releaser
        self.audit = audit
        self.last_reason = ""

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def check(self) -> None:
        """Call inside long work: raises StoodDown once the switch has been thrown."""
        if self._stop.is_set():
            raise StoodDown(self.last_reason or "stood down")

    def sleep(self, seconds: float) -> None:
        """time.sleep() that stand-down cuts short (raises StoodDown)."""
        if self._stop.wait(seconds):
            raise StoodDown(self.last_reason or "stood down")

    def on_stand_down(self, callback) -> None:
        with self._lock:
            self._callbacks.append(callback)

    def running(self) -> list[str]:
        with self._lock:
            return [t.name for t in self._tasks.values()]

    def run(self, fn, *args, name: str = "task", on_cancel=None, allow_when_stopped: bool = False,
            **kwargs):
        """Run fn on its own worker thread and wait for it.

        Stand-down makes this return at once by raising StoodDown, whatever fn is doing, and
        raises StoodDown inside the worker too. Work blocked inside a C call (a socket read)
        can't be interrupted by Python; on_cancel is where to close that socket. Either way
        the caller is released and the result, if one ever arrives, is thrown away.
        allow_when_stopped lets talk (brain calls) start while stood down; tools never use it.
        """
        task = _Task(name, on_cancel)

        def body():
            try:
                try:
                    with self._lock:
                        if task.cancelled:
                            return
                    task.result = fn(*args, **kwargs)
                except BaseException as exc:  # noqa: BLE001 - handed back to the caller
                    task.error = exc
                finally:
                    with self._lock:
                        task.finished = True
                    task.done.set()
            except StoodDown:
                pass  # arrived after the work ended; nothing left to stop

        with self._lock:
            if not allow_when_stopped:
                self.check()
            tid = next(self._ids)
            self._tasks[tid] = task
            worker = threading.Thread(target=body, name=f"jarvis-task-{name}", daemon=True)
            worker.start()
            task.thread_id = worker.ident
        try:
            task.done.wait()
        finally:
            with self._lock:
                self._tasks.pop(tid, None)
        if task.cancelled:
            raise StoodDown(self.last_reason or "stood down")
        if task.error is not None:
            raise task.error
        return task.result

    def stand_down(self, reason: str = "stand down", source: str = "code") -> StandDownReport:
        """Stop everything. Safe from any thread, never raises, never waits on the core."""
        started = time.perf_counter()
        errors: list[str] = []
        self.last_reason = reason
        self._stop.set()  # first: from here on nothing new starts
        with self._lock:
            tasks = list(self._tasks.values())
            callbacks = list(self._callbacks)
            for task in tasks:
                task.cancelled = True
                if task.thread_id and not task.finished:
                    try:
                        _raise_in_thread(task.thread_id)
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"interrupt {task.name}: {type(exc).__name__}")
                task.done.set()  # release the waiting caller now
        for cb in [t.on_cancel for t in tasks if t.on_cancel] + callbacks:
            try:
                cb()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"callback: {type(exc).__name__}")
        released = 0
        try:
            released = self.releaser(skip=_HOTKEY_KEYS if source == "hotkey" else frozenset())
        except Exception as exc:  # noqa: BLE001
            errors.append(f"release input: {type(exc).__name__}")
        report = StandDownReport(len(tasks), len(callbacks), released,
                                 round(time.perf_counter() - started, 4), errors)
        self._audit("stand_down", source=source, tasks_cancelled=report.tasks_cancelled,
                    inputs_released=released, errors=len(errors), seconds=report.seconds)
        return report

    def resume(self, source: str = "tom") -> None:
        """Only Tom's own "resume" calls this. Lets new tool calls through again."""
        self._stop.clear()
        self.last_reason = ""
        self._audit("resume", source=source)

    def _audit(self, action: str, **fields) -> None:
        if self.audit is None:
            return
        try:
            self.audit.write("killswitch", action=action, **fields)
        except Exception:  # noqa: BLE001 - logging must never stop the brakes
            pass


# ---------------------------------------------------------------- global hotkey


class HotkeyListener:
    """RegisterHotKey on a dedicated thread with its own message loop."""

    _ids = itertools.count(0xB000)

    def __init__(self, switch: KillSwitch, mods: int = MOD_CONTROL | MOD_ALT, vk: int = VK_ESCAPE,
                 label: str = HOTKEY_LABEL):
        self.switch = switch
        self.mods, self.vk, self.label = mods, vk, label
        self.id = next(self._ids)
        self.registered = False
        self.error = ""
        self.presses = 0
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._thread_native_id = 0

    def start(self, timeout: float = 3.0) -> bool:
        if sys.platform != "win32":
            self.error = "global hotkeys need Windows"
            return False
        self._thread = threading.Thread(target=self._loop, name="jarvis-killswitch-hotkey", daemon=True)
        self._thread.start()
        self._ready.wait(timeout)
        if not self._ready.is_set():
            self.error = "hotkey thread didn't start"
        return self.registered

    def _loop(self) -> None:
        self._thread_native_id = _kernel32.GetCurrentThreadId()
        if not _user32.RegisterHotKey(None, self.id, self.mods | MOD_NOREPEAT, self.vk):
            code = ctypes.get_last_error()
            if code == ERROR_HOTKEY_ALREADY_REGISTERED:
                self.error = (f"{self.label} is already taken by another program "
                              "(is Jarvis already running?)")
            else:
                self.error = f"RegisterHotKey failed (Windows error {code})"
            self._ready.set()
            return
        self.registered = True
        self._ready.set()
        msg = wintypes.MSG()
        try:
            while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY and msg.wParam == self.id:
                    self.presses += 1
                    self.switch.stand_down(f"{self.label} pressed", source="hotkey")
        finally:
            _user32.UnregisterHotKey(None, self.id)
            self.registered = False

    def stop(self, timeout: float = 2.0) -> None:
        if self._thread and self._thread.is_alive() and self._thread_native_id:
            _user32.PostThreadMessageW(self._thread_native_id, WM_QUIT, 0, 0)
            self._thread.join(timeout)


# ---------------------------------------------------------------- the one switch Jarvis uses

SWITCH = KillSwitch()


def stand_down(reason: str = "stand down") -> StandDownReport:
    return SWITCH.stand_down(reason)


def resume() -> None:
    SWITCH.resume()


def start_hotkey(switch: KillSwitch = SWITCH) -> HotkeyListener:
    listener = HotkeyListener(switch)
    listener.start()
    return listener
