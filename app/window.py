"""The main window: chat panel, status line, brain badge, privacy tag picker, spend meter,
confirmation cards for ACT-tier actions, and the notes galaxy on the right (app/galaxy.py).
Ctrl+G or the Galaxy button shows and hides it; the choice is remembered (QSettings).

Everything a brain or a tool says is shown as plain text, never as HTML, so a reply can't
draw buttons, links or images of its own into the window (law 4).
"""

from __future__ import annotations

import html

from PySide6.QtCore import QEvent, QSettings, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QMainWindow, QPlainTextEdit, QProgressBar,
    QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from PySide6.QtGui import QFont, QFontMetrics, QKeySequence, QShortcut

from app.galaxy import GalaxyView

from app.style import (
    BASE_PT, JARVIS_BUBBLE_CHARS, MUTED, STATE_COLOURS, TAG_COLOURS, TOM_BUBBLE_CHARS, make_icon,
)
from core.brains import TAGS

STATE_TEXT = {
    "starting": "Starting the core...",
    "warming": "Warming up the local brain...",
    "idle": "Idle",
    "thinking": "Thinking...",
    "acting": "Acting...",
    "waiting": "Waiting for your OK",
    "offline": "Core offline",
}
TAG_HELP = {
    "public": "public: may go to a cloud brain",
    "personal": "personal: stays on this machine unless config.yaml names a cloud brain for it",
    "work": "work: never leaves this machine",
}


def _label(text: str, name: str, selectable: bool = False) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName(name)
    lab.setTextFormat(Qt.TextFormat.PlainText)
    lab.setWordWrap(True)
    if selectable:
        lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lab


def _chars_wide(chars: int, fm: QFontMetrics | None = None) -> int:
    """Pixel width of a line of `chars` average characters (plus the bubble's padding)."""
    fm = fm or QFontMetrics(QFont("Segoe UI", BASE_PT))
    return fm.averageCharWidth() * chars + 30


class Bubble(QFrame):
    def __init__(self, who: str, text: str, meta: str = ""):
        super().__init__()
        self.setObjectName(f"bubble_{who}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(4)
        self.body = _label(text, "body", selectable=True)
        lay.addWidget(self.body)
        lines = [text]
        if meta:
            self.meta = _label(meta, "meta", selectable=True)
            lay.addWidget(self.meta)
            lines.append(meta)
        # As wide as the text needs, up to a reading-width line, however wide the window is.
        # (Qt's own guess for wrapped text is far too narrow, so we work it out.)
        self.body.ensurePolished()  # measure in the font the stylesheet really gives it
        fm = self.body.fontMetrics()
        natural = max(fm.horizontalAdvance(ln) for chunk in lines for ln in chunk.splitlines() or [""]) + 30
        self.cap = _chars_wide(TOM_BUBBLE_CHARS if who == "tom" else JARVIS_BUBBLE_CHARS, fm)
        self._want = min(self.cap, natural)
        self.setMaximumWidth(self.cap)

    def sizeHint(self):  # noqa: N802 - Qt name
        hint = super().sizeHint()
        hint.setWidth(self._want)
        return hint


class StreamBubble(QFrame):
    """Jarvis's reply as it streams in.

    A typing indicator until the first words arrive. Then words appear as they are written,
    dimmed, because nothing has checked them yet. When a sentence completes and passes the claims
    check (law 1) it turns normal. One that fails turns into a red flagged line the moment it
    completes, and is never shown as plain text after that. Code blocks become one block when
    they close. The meta line names the brain at once and becomes the receipt when the reply ends.

    Text is HTML-escaped before it is drawn, so a reply can never inject markup (law 4).
    """

    DOTS = ("●", "● ●", "● ● ●")

    def __init__(self, brain: str):
        super().__init__()
        self.setObjectName("bubble_jarvis")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(12, 8, 12, 8)
        self.lay.setSpacing(4)
        self.typing = _label(self.DOTS[-1], "typing")
        self.typing.setToolTip(f"{brain} is writing")
        self.lay.addWidget(self.typing)
        self.meta = _label(f"{brain} · answering…", "meta", selectable=True)
        self.lay.addWidget(self.meta)
        self.segments: list[list] = []  # [kind, label, checked raw text]; kind: text | flagged | code
        self.draft = ""  # words written but not yet checked: shown dimmed, never spoken
        self.flagged = 0
        self.finished = False
        self._tick = 0
        self._timer = QTimer(self, interval=400)
        self._timer.timeout.connect(self._animate)
        self._timer.start()
        self.body = self.typing  # tests and screenshots read .body like a Bubble's
        self.typing.ensurePolished()
        fm = self.typing.fontMetrics()
        self.cap = _chars_wide(JARVIS_BUBBLE_CHARS, fm)
        self.setMaximumWidth(self.cap)
        self._want = fm.horizontalAdvance(self.meta.text()) + 40

    # -- incoming ------------------------------------------------------------

    def add_draft(self, text: str) -> None:
        """Unchecked words, as they arrive."""
        if self.finished or not text:
            return
        self._drop_typing()
        self.draft += text
        self._render_tail()

    def add(self, msg: dict) -> None:
        """A checked unit: it replaces the same text at the front of the draft."""
        text, unit = str(msg.get("text") or ""), str(msg.get("unit") or "text")
        self._drop_typing()
        self.draft = self.draft[len(text):] if self.draft.startswith(text) else ""
        if msg.get("flagged") or unit == "code":
            self._close_open_text()
            if msg.get("flagged"):
                self.flagged += 1
                lab = _label(f"⚠ {text.strip()}  (No action was taken: no tool ran.)", "flagged", selectable=True)
                lab.setToolTip("This sentence claims something happened that no tool did, so it isn't true.")
                self._insert("flagged", lab, text)
            else:
                self._insert("code", _label(text.strip("\n"), "code", selectable=True), text)
        else:
            self._open_text()[2] += text
        self._render_tail()

    def finish(self, meta: str) -> None:
        self.finished = True
        self._timer.stop()
        self.draft = ""  # anything never checked is not left on screen as if it were said
        if self.typing is not None and not self.segments:
            self.typing.setText("(no words before it ended)")
        self._render_tail()
        self.meta.setText(meta)
        self._measure()

    # -- reading it back -------------------------------------------------------

    def text(self) -> str:
        """Everything checked and shown, as plain text (flagged lines marked)."""
        return "".join(raw if k != "flagged" else f"⚠ {raw}" for k, _, raw in self.segments).strip()

    def draft_text(self) -> str:
        return self.draft

    # -- internals ---------------------------------------------------------------

    def _animate(self) -> None:
        self._tick = (self._tick + 1) % len(self.DOTS)
        if self.typing is not None:
            self.typing.setText(self.DOTS[self._tick])

    def _drop_typing(self) -> None:
        if self.typing is not None:
            self._timer.stop()
            self.lay.removeWidget(self.typing)
            self.typing.deleteLater()
            self.typing = None

    def _insert(self, kind: str, lab: QLabel, raw: str) -> list:
        self.lay.insertWidget(self.lay.indexOf(self.meta), lab)
        seg = [kind, lab, raw]
        self.segments.append(seg)
        return seg

    def _open_text(self) -> list:
        """The text run new words join: the last segment, or a fresh one after a flagged line or code."""
        if self.segments and self.segments[-1][0] == "text":
            return self.segments[-1]
        lab = QLabel()
        lab.setObjectName("body")
        lab.setTextFormat(Qt.TextFormat.RichText)
        lab.setWordWrap(True)
        lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        seg = self._insert("text", lab, "")
        self.body = lab
        return seg

    def _close_open_text(self) -> None:
        """Before a flagged line or code block: the open run keeps only its checked words."""
        if self.segments and self.segments[-1][0] == "text":
            seg = self.segments[-1]
            if seg[2].strip():
                self._render(seg, "")
            else:  # it only ever held draft words, which are now the flagged sentence or the code
                self.lay.removeWidget(seg[1])
                seg[1].deleteLater()
                self.segments.pop()

    def _render_tail(self) -> None:
        if self.draft.strip():
            self._render(self._open_text(), self.draft)
        elif self.segments and self.segments[-1][0] == "text":
            seg = self.segments[-1]
            if seg[2].strip():
                self._render(seg, "")
            else:
                self.lay.removeWidget(seg[1])
                seg[1].deleteLater()
                self.segments.pop()
        self._measure()

    def _render(self, seg: list, draft: str) -> None:
        checked = seg[2]
        if seg is self.segments[0] or not any(s[0] == "text" for s in self.segments[:self.segments.index(seg)]):
            if checked.strip():
                checked = checked.lstrip()
            else:
                checked, draft = "", draft.lstrip()
        if draft.strip():
            draft = draft.rstrip()
        else:
            checked, draft = checked.rstrip(), ""

        def esc(t: str) -> str:
            return html.escape(t).replace("\n", "<br>")

        dim = f'<span style="color:{MUTED};">{esc(draft)}</span>' if draft else ""
        seg[1].setText(f'<span style="white-space:pre-wrap;">{esc(checked)}{dim}</span>')

    def _measure(self) -> None:
        fm = self.meta.fontMetrics()
        lines = [ln for _, _, raw in self.segments for ln in raw.splitlines()]
        lines += self.draft.splitlines() + [self.meta.text()]
        natural = max(fm.horizontalAdvance(ln) for ln in lines) + 40
        self._want = min(self.cap, max(self._want, natural))
        self.updateGeometry()

    def sizeHint(self):  # noqa: N802 - Qt name
        hint = super().sizeHint()
        hint.setWidth(self._want)
        return hint


class ApprovalCard(QFrame):
    """An ACT-tier action waiting for Tom: what, where, which data, and Approve / Deny."""

    approved = Signal(str)
    denied = Signal(str)

    def __init__(self, msg: dict):
        super().__init__()
        self.setObjectName("card")
        self.approval_id = str(msg.get("id"))
        self.remaining = int(msg.get("seconds") or 60)
        self.open = True
        grid = QGridLayout(self)
        grid.setContentsMargins(14, 10, 14, 10)
        grid.setHorizontalSpacing(12)
        grid.addWidget(_label(f"Jarvis wants to act ({msg.get('tool')}, ACT tier)", "card_title"), 0, 0, 1, 2)
        for row, (key, value) in enumerate((("What", msg.get("action")), ("Where", msg.get("target")),
                                            ("Data", msg.get("data"))), start=1):
            grid.addWidget(_label(key, "card_key"), row, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(_label(str(value or "-"), "body", selectable=True), row, 1)
        grid.setColumnStretch(1, 1)
        buttons = QHBoxLayout()
        self.state = _label("", "card_state")
        buttons.addWidget(self.state, 1)
        self.deny_btn = QPushButton("Deny")
        self.deny_btn.setObjectName("deny")
        self.approve_btn = QPushButton("Approve")
        self.approve_btn.setObjectName("approve")
        buttons.addWidget(self.deny_btn)
        buttons.addWidget(self.approve_btn)
        grid.addLayout(buttons, 4, 0, 1, 2)
        self.approve_btn.clicked.connect(self._approve)
        self.deny_btn.clicked.connect(self._deny)
        self._timer = QTimer(self, interval=1000)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._show_remaining()

    def _show_remaining(self) -> None:
        self.state.setText(f"This yes covers this one action only. {self.remaining} s left to decide.")

    def _tick(self) -> None:
        self.remaining -= 1
        if self.remaining <= 0:
            self.close_card("Expired: not approved in time, so nothing was done.")
        else:
            self._show_remaining()

    def _approve(self) -> None:
        if self.open:
            self.close_card("Approved. Running...")
            self.approved.emit(self.approval_id)

    def _deny(self) -> None:
        if self.open:
            self.close_card("Denied. Nothing was done.")
            self.denied.emit(self.approval_id)

    def close_card(self, text: str) -> None:
        self.open = False
        self._timer.stop()
        # A decided card has nothing left to click, so the buttons go entirely.
        self.approve_btn.setEnabled(False)
        self.deny_btn.setEnabled(False)
        self.approve_btn.hide()
        self.deny_btn.hide()
        self.state.setText(text)
        self.setProperty("done", True)
        self.style().unpolish(self)
        self.style().polish(self)


class SourcesRow(QWidget):
    """'From memory:' and one small button per note the answer was given. Clicking one makes
    that note's star pulse. Button text is plain (and '&' is doubled so Qt draws it)."""

    pulse = Signal(int)

    def __init__(self, sources: list[dict]):
        super().__init__()
        self.setObjectName("sources")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(_label("From memory:", "notice_info"))
        self.buttons = []
        for src in sources:
            heads = [str(h) for h in src.get("headings") or []]
            text = str(src.get("note")) + (f" ({'; '.join(heads)})" if heads else "")
            btn = QPushButton(text.replace("&", "&&"))
            btn.setObjectName("source")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip("Show this note in the galaxy")
            if src.get("id") is not None:
                btn.clicked.connect(lambda _=False, i=int(src["id"]): self.pulse.emit(i))
            lay.addWidget(btn)
            self.buttons.append(btn)
        lay.addStretch(1)

    def text(self) -> str:
        return "From memory: " + ", ".join(b.text().replace("&&", "&") for b in self.buttons)


class Composer(QPlainTextEdit):
    """Enter sends, Shift+Enter makes a new line."""

    submitted = Signal()

    def keyPressEvent(self, event):  # noqa: N802 - Qt name
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.submitted.emit()
            return
        super().keyPressEvent(event)


class MainWindow(QMainWindow):
    def __init__(self, controller, settings: QSettings | None = None):
        super().__init__()
        self.controller = controller
        self.settings = settings if settings is not None else QSettings("Jarvis", "Jarvis")
        self.cards: dict[str, ApprovalCard] = {}
        self.streams: dict = {}  # reply id -> its StreamBubble, while it streams
        self.setWindowTitle("Jarvis")
        self.setWindowIcon(make_icon())
        self.resize(1180, 720)
        self.setMinimumSize(420, 420)
        self._told_about_tray = False

        root = QWidget(objectName="root")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.setCentralWidget(root)

        # header: status line, brain badge, spend meter, stand down
        header = QFrame(objectName="header")
        h = QHBoxLayout(header)
        h.setContentsMargins(14, 8, 14, 8)
        h.setSpacing(10)
        self.dot = QLabel("●")
        self.status_label = _label("", "status")
        self.status_label.setWordWrap(True)  # a narrow window wraps the status, never clips it
        h.addWidget(self.dot)
        h.addWidget(self.status_label, 1)
        self.badge = _label("no reply yet", "badge")
        self.badge.setWordWrap(False)
        self.badge.setToolTip("The brain that really answered, and the model id read from its reply.")
        h.addWidget(self.badge)
        meter_box = QVBoxLayout()
        meter_box.setSpacing(2)
        self.meter_label = _label("EUR -", "meter")
        self.meter_label.setWordWrap(False)
        self.meter_bar = QProgressBar()
        self.meter_bar.setRange(0, 1000)
        self.meter_bar.setTextVisible(False)
        meter_box.addWidget(self.meter_label)
        meter_box.addWidget(self.meter_bar)
        h.addLayout(meter_box)
        self.standdown_btn = QPushButton("Stand down")
        self.standdown_btn.setObjectName("standdown")
        self.standdown_btn.setToolTip("Stops everything at once (same as Ctrl+Alt+Esc or typing \"stand down\").")
        self.standdown_btn.clicked.connect(lambda: self.controller.stand_down("window"))
        self.galaxy_btn = QPushButton("Galaxy")
        self.galaxy_btn.setObjectName("galaxy_toggle")
        self.galaxy_btn.setCheckable(True)
        self.galaxy_btn.setToolTip("Show or hide the notes galaxy (Ctrl+G)")
        self.galaxy_btn.clicked.connect(lambda: self.toggle_galaxy())
        h.addWidget(self.galaxy_btn)
        h.addWidget(self.standdown_btn)
        outer.addWidget(header)

        # Shown only while a script (Claude Code, a live test) is driving this window, so Tom
        # never mistakes it for his own Jarvis and types into it.
        self.test_banner = _label("", "test_banner")
        self.test_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.test_banner.hide()
        outer.addWidget(self.test_banner)

        # body: the chat column on the left, the galaxy panel on the right (about a third)
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        chat = QVBoxLayout()
        chat.setContentsMargins(0, 0, 0, 0)
        chat.setSpacing(0)
        body.addLayout(chat, 2)
        self.galaxy_panel = QFrame(objectName="galaxy_panel")
        gp = QVBoxLayout(self.galaxy_panel)
        gp.setContentsMargins(0, 0, 0, 0)
        gp.setSpacing(0)
        # Room for Jarvis's line face (Phase 2): an empty slot above the sky, zero height for now.
        self.face_slot = QWidget(objectName="face_slot")
        self.face_slot.setFixedHeight(0)
        gp.addWidget(self.face_slot)
        self.galaxy = GalaxyView()
        gp.addWidget(self.galaxy, 1)
        body.addWidget(self.galaxy_panel, 1)
        outer.addLayout(body, 1)
        self.galaxy.open_requested.connect(self.controller.open_note)
        self.galaxy.rearrange_requested.connect(self.controller.rearrange)
        QShortcut(QKeySequence("Ctrl+G"), self, activated=lambda: self.toggle_galaxy())

        # transcript
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget(objectName="transcript")
        self.items = QVBoxLayout(inner)
        self.items.setContentsMargins(16, 14, 16, 14)
        self.items.setSpacing(10)
        self.items.addStretch(1)
        self.scroll.setWidget(inner)
        chat.addWidget(self.scroll, 1)
        # Follow new messages unless Tom has scrolled up to read; then offer a jump-down button.
        self._follow = True
        bar = self.scroll.verticalScrollBar()
        bar.valueChanged.connect(self._scrolled)
        bar.rangeChanged.connect(self._grew)
        self.new_btn = QPushButton("New message ↓", self.scroll)
        self.new_btn.setObjectName("newmsg")
        self.new_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.new_btn.clicked.connect(self.jump_to_bottom)
        self.new_btn.hide()
        self.scroll.installEventFilter(self)
        self.last_item: QWidget | None = None

        # composer: tag picker, text box, send
        composer = QFrame(objectName="composer")
        c = QHBoxLayout(composer)
        c.setContentsMargins(14, 10, 14, 10)
        c.setSpacing(10)
        self.tag = QComboBox()
        for t in TAGS:
            self.tag.addItem(t, t)
            self.tag.setItemData(self.tag.count() - 1, TAG_HELP[t], Qt.ItemDataRole.ToolTipRole)
        self.tag.setCurrentIndex(TAGS.index("personal"))
        self.tag.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.tag.setMinimumContentsLength(max(len(t) for t in TAGS) + 2)
        self.tag.currentIndexChanged.connect(self._tag_changed)
        c.addWidget(self.tag, 0, Qt.AlignmentFlag.AlignBottom)
        self.input = Composer()
        self.input.setPlaceholderText("Ask Jarvis.  \"stand down\" stops everything.  /selftest tries an ACT card.")
        self.input.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.input.setFixedHeight(self.input.fontMetrics().lineSpacing() * 3 + 20)
        self.input.submitted.connect(self.send)
        c.addWidget(self.input, 1)
        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("send")
        self.send_btn.clicked.connect(self.send)
        c.addWidget(self.send_btn, 0, Qt.AlignmentFlag.AlignBottom)
        chat.addWidget(composer)

        controller.status.connect(self.show_status)
        controller.answer.connect(self.show_answer)
        controller.stream_started.connect(self.start_reply)
        controller.draft.connect(self.add_draft)
        controller.sentence.connect(self.add_sentence)
        controller.done.connect(self.finish_reply)
        controller.refusal.connect(self.show_refusal)
        controller.notice.connect(self.add_notice)
        controller.approval.connect(self.add_card)
        controller.tool_result.connect(self.show_tool_result)
        controller.approvals_cleared.connect(self.clear_cards)
        controller.meter.connect(self.show_meter)
        controller.galaxy.connect(self.galaxy.set_stars)
        controller.recall.connect(self.galaxy.light)
        self._tag_changed()
        self.show_status(controller.state, controller.stopped)
        self.toggle_galaxy(self._galaxy_saved())

    # -- adding things to the transcript -----------------------------------

    def _add(self, widget: QWidget, align=None) -> None:
        row = QHBoxLayout()
        if align == "right":
            row.addStretch(1)
            row.addWidget(widget)
        elif align == "center":
            row.addWidget(widget, 1)
        else:
            row.addWidget(widget)
            row.addStretch(1)
        self.items.insertLayout(self.items.count() - 1, row)
        self.last_item = widget
        if self._follow:
            QTimer.singleShot(0, self._to_bottom)
        else:
            self._place_new_btn()
            self.new_btn.show()
            self.new_btn.raise_()

    # -- scrolling ---------------------------------------------------------

    def _to_bottom(self) -> None:
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _scrolled(self, value: int) -> None:
        bar = self.scroll.verticalScrollBar()
        self._follow = value >= bar.maximum() - 24
        if self._follow:
            self.new_btn.hide()

    def _grew(self, _min: int, maximum: int) -> None:
        # Content got taller (a new message, or text re-wrapping): stay at the bottom if following.
        if self._follow:
            self.scroll.verticalScrollBar().setValue(maximum)

    def jump_to_bottom(self) -> None:
        self._follow = True
        self._to_bottom()
        self.new_btn.hide()

    def _place_new_btn(self) -> None:
        self.new_btn.adjustSize()
        vp = self.scroll.viewport().geometry()
        self.new_btn.move(vp.x() + (vp.width() - self.new_btn.width()) // 2,
                          vp.y() + vp.height() - self.new_btn.height() - 12)

    def eventFilter(self, obj, event):  # noqa: N802 - Qt name
        if obj is self.scroll and event.type() == event.Type.Resize and self.new_btn.isVisible():
            self._place_new_btn()
        return super().eventFilter(obj, event)

    def add_notice(self, text: str, kind: str = "info") -> None:
        lab = _label(text, f"notice_{kind}", selectable=True)
        lab.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self._add(lab, "center")

    def send(self) -> None:
        text = self.input.toPlainText().strip()
        if not text:
            return
        self.input.clear()
        tag = self.tag.currentData()
        self._add(Bubble("tom", text, tag), "right")
        self.controller.submit(text, tag)

    # -- showing what the core says ----------------------------------------

    def show_status(self, state: str, stopped: bool) -> None:
        text = STATE_TEXT.get(state, state)
        if stopped and state != "offline":
            text += "  ·  stood down"
        colour = STATE_COLOURS.get(state, STATE_COLOURS["idle"])
        if stopped:
            colour = STATE_COLOURS["offline"]
        self.galaxy.set_stopped(stopped)
        self.status_label.setText(text)
        self.status_label.setToolTip("Stood down: tools are paused until you say \"resume\"." if stopped else "")
        self.dot.setStyleSheet(f"color: {colour};")

    def show_answer(self, msg: dict) -> None:
        brain, model = msg.get("brain") or "?", msg.get("model") or "?"
        # Law 2: the badge is the receipt's brain and the model id read from the reply.
        self.badge.setText(f"{brain} · {model}")
        meta = f"{brain} · {model} · {float(msg.get('seconds') or 0):.1f} s"
        if msg.get("cost_eur"):
            meta += f" · EUR {float(msg['cost_eur']):.4f}"
        self._add(Bubble("jarvis", str(msg.get("text") or "").strip(), meta))
        self.galaxy.answered(msg.get("id"))
        sources = msg.get("sources") or []
        if sources:
            # The notes this answer was given, so Tom can check where it came from; a click
            # makes that note's star pulse.
            row = SourcesRow(sources)
            row.pulse.connect(self.galaxy.pulse)
            self._add(row, "center")
        for note in msg.get("notes") or []:
            self.add_notice(str(note), "warn")
        if msg.get("warning"):
            # Law 1: the reply claims an action no tool carried out. Last, in red, so it's seen.
            self.add_notice("⚠ " + str(msg["warning"]), "stop")

    # -- a reply streaming in ------------------------------------------------

    def start_reply(self, msg: dict) -> None:
        """The brain call has begun: a bubble with a typing indicator, and the brain's name at once."""
        brain = str(msg.get("brain") or "?")
        bubble = StreamBubble(brain)
        self.streams[msg.get("id")] = bubble
        self.badge.setText(f"{brain} · answering…")  # the model id waits for the reply's receipt (law 2)
        self._add(bubble)

    def add_draft(self, msg: dict) -> None:
        bubble = self.streams.get(msg.get("id"))
        if bubble is not None:
            bubble.add_draft(str(msg.get("text") or ""))
            if self._follow:
                QTimer.singleShot(0, self._to_bottom)

    def add_sentence(self, msg: dict) -> None:
        bubble = self.streams.get(msg.get("id"))
        if bubble is None:
            return
        bubble.add(msg)
        if self._follow:
            QTimer.singleShot(0, self._to_bottom)

    def finish_reply(self, msg: dict) -> None:
        bubble = self.streams.pop(msg.get("id"), None)
        brain, model = msg.get("brain") or "?", msg.get("model")
        result = str(msg.get("result") or "completed")
        if model:
            self.badge.setText(f"{brain} · {model}")  # law 2: the model id read from the reply
        meta = f"{brain} · {model or 'no model id (stopped before the reply began)'} · " \
               f"{float(msg.get('seconds') or 0):.1f} s"
        if msg.get("cost_eur"):
            meta += f" · EUR {float(msg['cost_eur']):.4f}" + (" (estimated, stopped early)" if msg.get("estimated") else "")
        if result == "stopped":
            meta += " · stopped"
        elif result == "cancelled":
            meta += " · cancelled: you sent a new message"
        elif result == "error":
            meta += " · didn't finish"
        if bubble is not None:
            bubble.finish(meta)
        self.galaxy.answered(msg.get("id"))
        sources = msg.get("sources") or []
        if sources:
            row = SourcesRow(sources)
            row.pulse.connect(self.galaxy.pulse)
            self._add(row, "center")
        if msg.get("error"):
            self.add_notice(str(msg["error"]), "warn")
        for note in msg.get("notes") or []:
            self.add_notice(str(note), "warn")
        if msg.get("warning"):
            # Law 1, whole-reply check: last, in red, so it's seen.
            self.add_notice("⚠ " + str(msg["warning"]), "stop")

    def show_refusal(self, msg: dict) -> None:
        self.galaxy.answered(msg.get("id"))
        self.badge.setText("no brain answered")
        for note in msg.get("notes") or []:
            self.add_notice(str(note), "warn")
        self._add(Bubble("refusal", str(msg.get("text") or "Refused.")))

    def add_card(self, msg: dict) -> None:
        card = ApprovalCard(msg)
        card.approved.connect(self.controller.approve)
        card.denied.connect(self.controller.deny)
        self.cards[card.approval_id] = card
        self._add(card)
        self.activateWindow()

    def show_tool_result(self, msg: dict) -> None:
        card = self.cards.pop(str(msg.get("id")), None)
        decision = msg.get("decision")
        if card is not None:
            if msg.get("confirmed"):
                card.close_card("Done, with a receipt.")
            elif decision == "denied":
                card.close_card("Denied. Nothing was done.")
            else:
                card.close_card("Not done.")
        text = str(msg.get("message") or "")
        if msg.get("confirmed"):
            text = "✓ " + text
        self._add(Bubble("jarvis" if msg.get("confirmed") else "refusal", text, str(msg.get("tool") or "")))
        if msg.get("loud"):
            # A failure Tom must not miss (a note that wasn't saved): red line, window to the front.
            self.add_notice("⚠ " + text, "stop")
            self.show_and_raise()

    def clear_cards(self) -> None:
        for card in self.cards.values():
            if card.open:
                card.close_card("Cancelled by stand down. Nothing was done.")
        self.cards.clear()

    def show_meter(self, msg: dict) -> None:
        limit = float(msg.get("limit") or 0)
        spent = msg.get("spent")
        if spent is None:
            self.meter_label.setText("spend meter unreadable")
            self.meter_label.setToolTip(str(msg.get("error") or ""))
            self.meter_bar.setValue(1000)
            over = True
        else:
            spent = float(spent)
            self.meter_label.setText(f"EUR {spent:.2f} of {limit:.2f} this month")
            self.meter_label.setToolTip(f"EUR {spent:.4f} spent on cloud brains this month.")
            self.meter_bar.setValue(int(1000 * min(1.0, spent / limit)) if limit > 0 else 1000)
            over = limit <= 0 or spent >= limit
        self.meter_bar.setProperty("over", over)
        self.meter_bar.style().unpolish(self.meter_bar)
        self.meter_bar.style().polish(self.meter_bar)

    def _tag_changed(self) -> None:
        tag = self.tag.currentData()
        self.controller.set_view(tag)  # work stars only appear in a work conversation
        self.tag.setToolTip(TAG_HELP.get(tag, ""))
        self.tag.setStyleSheet(f"QComboBox {{ color: {TAG_COLOURS.get(tag, '#e4e7ee')}; }}")

    def show_test_banner(self, text: str = "Test run: Claude Code is driving") -> None:
        """A bar across the window while a script drives it. Plain text, like everything else."""
        self.test_banner.setText(text)
        self.test_banner.show()
        self.setWindowTitle(f"Jarvis ({text})")

    # -- the galaxy panel --------------------------------------------------

    def _galaxy_saved(self) -> bool:
        value = self.settings.value("galaxy/visible", True)
        return value not in (False, "false", "0", 0)

    def toggle_galaxy(self, show: bool | None = None) -> None:
        show = (not self.galaxy_panel.isVisibleTo(self)) if show is None else bool(show)
        self.galaxy_panel.setVisible(show)
        self.galaxy_btn.setChecked(show)
        self.settings.setValue("galaxy/visible", show)

    def changeEvent(self, event):  # noqa: N802 - Qt name
        if event.type() == QEvent.Type.WindowStateChange:
            self.galaxy.set_paused(self.isMinimized())  # nothing moves while minimised
        super().changeEvent(event)

    # -- window behaviour --------------------------------------------------

    def show_and_raise(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()
        self.input.setFocus()

    def closeEvent(self, event):  # noqa: N802 - Qt name
        """Closing the window keeps Jarvis in the tray. Quit is in the tray menu."""
        if getattr(self, "keep_in_tray", True):
            event.ignore()
            self.hide()
            if not self._told_about_tray and hasattr(self, "tray"):
                self._told_about_tray = True
                self.tray.showMessage("Jarvis", "Still running in the tray. Quit is in its menu.",
                                      make_icon(), 4000)
        else:
            event.accept()
