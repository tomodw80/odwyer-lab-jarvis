"""The one place the tray, the window and typed words all go through.

stand_down() and resume() here are THE functions: the tray menu, the window's button and typed
"stand down" / "resume" in the chat panel all call them (law 6). The hotkey lives in the core
process, where the work runs, and its stand-down reaches us as a "stood_down" message.

Backstop: if the core doesn't confirm a stand-down within ACK_MS, or isn't connected at all,
we end the core process. Whatever it was doing stops with it.
"""

from __future__ import annotations

import itertools

from PySide6.QtCore import QObject, QTimer, Signal

from core.brains import TAGS
from core.killswitch import heard

ACK_MS = 2000
SELFTEST_COMMAND = "/selftest"


class Controller(QObject):
    status = Signal(str, bool)  # state (starting/idle/thinking/acting/waiting/offline), stood down?
    answer = Signal(dict)  # a whole reply at once (a router that can't stream)
    stream_started = Signal(dict)  # a reply has started: {id, brain}
    draft = Signal(dict)  # words as they arrive, not yet checked (shown dimmed, never spoken)
    sentence = Signal(dict)  # one checked sentence, list item or code block
    done = Signal(dict)  # the reply ended: the receipt, and how it ended
    refusal = Signal(dict)
    notice = Signal(str, str)  # text, kind: info | ok | warn | stop
    approval = Signal(dict)
    tool_result = Signal(dict)
    approvals_cleared = Signal()
    meter = Signal(dict)
    galaxy = Signal(dict)  # the star list (ids, titles, tags, positions; never note text)
    recall = Signal(dict)  # the notes picked for the question being answered

    def __init__(self, link, parent=None):
        super().__init__(parent)
        self.link = link
        self.state = "starting"
        self.stopped = False
        self._ids = itertools.count(1)
        self.view = "personal"  # the conversation tag the window shows; the core sends stars for it
        self._ack = QTimer(self, singleShot=True, interval=ACK_MS)
        self._ack.timeout.connect(self._no_ack)
        link.message.connect(self._on_message)
        link.linked.connect(self._on_linked)
        link.problem.connect(lambda text: self.notice.emit(text, "warn"))

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        self._set_state("starting")
        self.link.start()

    def shutdown(self) -> None:
        self.link.stop()

    # -- what Tom types ----------------------------------------------------

    def submit(self, text: str, tag: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        said = heard(text)  # Tom's own words only, never data (law 4)
        if said == "stand_down":
            self.stand_down("typed")
            return
        if said == "resume":
            self.resume("typed")
            return
        if tag not in TAGS:
            tag = "personal"
        if text.lower().startswith(SELFTEST_COMMAND):
            msg = {"type": "selftest", "slow": "slow" in text.lower(), "tag": tag}
        else:
            msg = {"type": "ask", "id": next(self._ids), "text": text, "tag": tag}
        if not self.link.send(msg):
            self.notice.emit("The core isn't connected, so nothing was sent. Say \"resume\" to start it.", "warn")

    # -- the galaxy --------------------------------------------------------

    def set_view(self, tag: str) -> None:
        """The conversation tag changed: the core sends the stars that tag may see."""
        if tag in TAGS:
            self.view = tag
            self.link.send({"type": "view", "tag": tag})

    def open_note(self, note_id: int) -> None:
        """Tom clicked a star. Only the id goes to the core: it finds and checks the path itself."""
        if not self.link.send({"type": "open_note", "id": int(note_id)}):
            self.notice.emit("The core isn't connected, so I can't open that note.", "warn")

    def rearrange(self) -> None:
        self.link.send({"type": "rearrange"})

    def approve(self, approval_id: str) -> None:
        if not self.link.send({"type": "approve", "id": approval_id}):
            self.notice.emit("The core isn't connected, so nothing was approved.", "warn")

    def deny(self, approval_id: str) -> None:
        self.link.send({"type": "deny", "id": approval_id})

    # -- the kill switch ---------------------------------------------------

    def stand_down(self, source: str = "tray") -> None:
        """Stop everything. Tray, window button and typed words all land here."""
        if self.link.send({"type": "stand_down", "source": source}):
            self._ack.start()
        else:
            self._hard_stop("the core isn't connected")

    def _no_ack(self) -> None:
        self._hard_stop(f"the core didn't confirm within {ACK_MS / 1000:.0f} s")

    def _hard_stop(self, why: str) -> None:
        self.stopped = True
        if self.link.running():
            self.link.kill()
            self.notice.emit(f"Stood down the hard way: {why}, so I ended the core process. "
                             "Say \"resume\" to start it again.", "stop")
        else:
            self.notice.emit("Stood down. Nothing was running.", "stop")
        self.approvals_cleared.emit()
        self._set_state("offline")

    def resume(self, source: str = "tray") -> None:
        if self.link.send({"type": "resume", "source": source}):
            return
        if not self.link.running():
            self.notice.emit("Starting the core again.", "info")
            self.stopped = False
            self.start()

    # -- what the core says ------------------------------------------------

    def _set_state(self, state: str) -> None:
        self.state = state
        self.status.emit(state, self.stopped)

    def _on_linked(self, up: bool) -> None:
        if not up:
            self.approvals_cleared.emit()
            self._set_state("offline")

    def _on_message(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "ready":
            self.stopped = bool(msg.get("stopped"))
            self.link.send({"type": "view", "tag": self.view})  # ask for this tag's stars
            hk = msg.get("hotkey") or {}
            if hk.get("ok"):
                self.notice.emit(f"Ready. {hk.get('label', 'The hotkey')} stops everything.", "info")
            else:
                self.notice.emit(f"The kill switch hotkey isn't registered: {hk.get('error')}. "
                                 "The tray's Stand down and typed \"stand down\" still work.", "warn")
            for name, st in (msg.get("brains") or {}).items():
                if not st.get("ok"):
                    self.notice.emit(f"{name} is unavailable: {st.get('reason')}", "warn")
        elif kind == "status":
            self.stopped = bool(msg.get("stopped"))
            self._set_state(str(msg.get("state") or "idle"))
        elif kind == "answer":
            self.answer.emit(msg)
        elif kind == "stream":
            self.stream_started.emit(msg)
        elif kind == "draft":
            self.draft.emit(msg)
        elif kind == "sentence":
            self.sentence.emit(msg)
        elif kind == "done":
            self.done.emit(msg)
        elif kind == "refusal":
            self.refusal.emit(msg)
        elif kind == "approval":
            self.approval.emit(msg)
        elif kind == "tool_result":
            self.tool_result.emit(msg)
        elif kind == "approvals_cleared":
            self.approvals_cleared.emit()
        elif kind == "meter":
            self.meter.emit(msg)
        elif kind == "galaxy":
            self.galaxy.emit(msg)
        elif kind == "recall":
            self.recall.emit(msg)
        elif kind == "stood_down":
            self._ack.stop()
            self.stopped = True
            self.notice.emit("Stood down: everything in flight was stopped and tools are paused. "
                             "Say \"resume\" when you want me to carry on.", "stop")
            self._set_state(self.state)
        elif kind == "resumed":
            self.stopped = False
            self.notice.emit("Resumed.", "ok")
            self._set_state(self.state)
        elif kind == "warmed":
            if msg.get("ok"):
                for item in msg.get("loaded") or []:
                    self.notice.emit(f"{item.get('brain')} brain ready: {item.get('model')} "
                                     f"(loaded in {float(item.get('seconds') or 0):.0f} s).", "info")
            else:
                self.notice.emit(f"Couldn't warm up the local brain ({msg.get('error')}). "
                                 "The first local answer will be slow.", "warn")
        elif kind == "notice":
            level = str(msg.get("kind") or "info")
            self.notice.emit(str(msg.get("text") or ""), level if level in ("info", "ok", "warn", "stop") else "info")
        elif kind == "error":
            self.notice.emit(str(msg.get("text") or "The core reported an error."), "warn")
