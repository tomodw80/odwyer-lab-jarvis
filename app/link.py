"""The app's line to the core process: start it, hand it a session token, talk over a websocket.

The core runs as its own process (python -m core.server). We write a fresh random token to its
stdin, it prints the port it bound on 127.0.0.1, we connect and say hello with the token.
The token lives only in this object's memory and the core's: never on a command line, in a
file, a log or on screen (law 9). We keep the core's stdin open; closing it tells the core to go.
"""

from __future__ import annotations

import json
import secrets
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, QUrl, Signal
from PySide6.QtWebSockets import QWebSocket

from core.config import REPO_DIR

START_TIMEOUT_MS = 60_000  # the core checks every brain's live model list before it opens
STOP_TIMEOUT_MS = 8_000  # room for the core to release the local model (it allows itself 5 s)


def core_python() -> str:
    """pythonw.exe beside our interpreter if there is one, so the core never opens a console."""
    exe = Path(sys.executable)
    windowless = exe.with_name("pythonw.exe")
    return str(windowless if windowless.exists() else exe)


class CoreLink(QObject):
    message = Signal(dict)  # every message from the core
    linked = Signal(bool)  # True once the core has accepted our token, False when the link drops
    problem = Signal(str)  # something Tom should be told about the link itself

    def __init__(self, parent=None):
        super().__init__(parent)
        self.proc: QProcess | None = None
        self.ws = QWebSocket()  # no origin: the core refuses anything that sends one
        self.ws.connected.connect(self._on_open)
        self.ws.disconnected.connect(self._on_closed)
        self.ws.textMessageReceived.connect(self._on_text)
        self.connected = False
        self._token = ""
        self._stdout = b""
        self._stderr = b""
        self._stopping = False
        self._killed = False
        self._start_timer = QTimer(self, singleShot=True, interval=START_TIMEOUT_MS)
        self._start_timer.timeout.connect(self._start_timed_out)

    # -- process -----------------------------------------------------------

    def running(self) -> bool:
        return self.proc is not None and self.proc.state() != QProcess.ProcessState.NotRunning

    def start(self) -> None:
        if self.running():
            return
        self._token = secrets.token_urlsafe(32)
        self._stdout = self._stderr = b""
        self._stopping = self._killed = False
        proc = QProcess(self)
        proc.setWorkingDirectory(str(REPO_DIR))
        proc.setProgram(core_python())
        proc.setArguments(["-m", "core.server"])
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(self._on_stdout)
        proc.readyReadStandardError.connect(self._on_stderr)
        proc.finished.connect(self._on_finished)
        self.proc = proc
        proc.start()
        if not proc.waitForStarted(10_000):
            self.problem.emit(f"I couldn't start the core process ({proc.errorString()}).")
            self.proc = None
            return
        proc.write((self._token + "\n").encode("ascii"))
        self._start_timer.start()

    def _start_timed_out(self) -> None:
        if not self.connected:
            self.problem.emit("The core didn't come up within 60 s, so I ended it. "
                              "Run python preflight.py to see what's wrong.")
            self.kill()

    def _on_stdout(self) -> None:
        self._stdout += bytes(self.proc.readAllStandardOutput())
        if b"\n" not in self._stdout:
            return
        line, self._stdout = self._stdout.split(b"\n", 1)
        try:
            port = int(json.loads(line.decode("utf-8"))["port"])
            if not 0 < port < 65536:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            self.problem.emit("The core said something I didn't expect on startup, so I ended it.")
            self.kill()
            return
        self.ws.open(QUrl(f"ws://127.0.0.1:{port}"))

    def _on_stderr(self) -> None:
        chunk = bytes(self.proc.readAllStandardError())
        self._stderr = (self._stderr + chunk)[-4000:]
        try:
            sys.stderr.write(chunk.decode("utf-8", "replace"))
        except Exception:  # noqa: BLE001 - no console under pythonw
            pass

    def _last_error_line(self) -> str:
        lines = [ln.strip() for ln in self._stderr.decode("utf-8", "replace").splitlines() if ln.strip()]
        return lines[-1] if lines else ""

    def _on_finished(self, code: int, _status) -> None:
        self._start_timer.stop()
        was_connected = self.connected
        self.connected = False
        if self._killed:
            self.problem.emit("The core process has been ended.")
        elif not self._stopping:
            why = self._last_error_line()
            self.problem.emit(f"The core stopped (exit code {code})." + (f" {why}" if why else ""))
        if was_connected:
            self.linked.emit(False)

    def kill(self) -> None:
        """The hard stop: end the core process at once. Everything it was doing stops with it."""
        if self.running():
            self._killed = True
            self.proc.kill()
        self.ws.abort()

    def stop(self) -> None:
        """Polite shutdown on Quit: ask, close its stdin, wait a moment, then make sure."""
        self._stopping = True
        self.send({"type": "shutdown"})
        if self.running():
            self.proc.closeWriteChannel()
            if not self.proc.waitForFinished(STOP_TIMEOUT_MS):
                self.proc.kill()
                self.proc.waitForFinished(1000)
        self.ws.abort()

    # -- websocket ---------------------------------------------------------

    def _on_open(self) -> None:
        self.ws.sendTextMessage(json.dumps({"type": "hello", "token": self._token}))

    def _on_closed(self) -> None:
        if self.connected:
            self.connected = False
            self.linked.emit(False)

    def _on_text(self, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except ValueError:
            return
        if not isinstance(msg, dict):
            return
        if msg.get("type") == "ready" and not self.connected:
            self.connected = True
            self._start_timer.stop()
            self.linked.emit(True)
        self.message.emit(msg)

    def send(self, msg: dict) -> bool:
        if not self.connected:
            return False
        self.ws.sendTextMessage(json.dumps(msg))
        return True
