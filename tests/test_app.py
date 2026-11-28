"""Desktop app tests, run headless (Qt offscreen). The core link is faked: no process, no socket."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtCore import QObject, Signal  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from app import controller as controller_mod  # noqa: E402
from app.controller import Controller  # noqa: E402
from app.tray import Tray  # noqa: E402
from app.window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class FakeLink(QObject):
    message = Signal(dict)
    linked = Signal(bool)
    problem = Signal(str)

    def __init__(self):
        super().__init__()
        self.sent = []
        self.connected = True
        self.alive = True
        self.killed = False
        self.started = 0

    def send(self, msg):
        if not self.connected:
            return False
        self.sent.append(msg)
        return True

    def running(self):
        return self.alive

    def kill(self):
        self.killed = True
        self.alive = False
        self.connected = False

    def start(self):
        self.started += 1
        self.alive = True

    def stop(self):
        self.alive = False


@pytest.fixture
def ui(qapp, tmp_path):
    from PySide6.QtCore import QSettings
    link = FakeLink()
    ctl = Controller(link)
    # A throwaway settings file: tests never touch the real app's remembered choices.
    win = MainWindow(ctl, settings=QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat))
    tray = Tray(ctl, win)
    yield link, ctl, win, tray
    win.keep_in_tray = False
    win.close()


def wait_for(condition, ms=2000):
    """Let Qt run until condition() is true, up to ms. A fixed sleep races on a busy machine."""
    for _ in range(ms // 20):
        if condition():
            return True
        QTest.qWait(20)
    return condition()


def typed(win, text):
    win.input.setPlainText(text)
    win.send()


def answer(model="claude-haiku-5-5-20261101", brain="cloud_fast"):
    return {"type": "answer", "id": 1, "text": "Paris.", "brain": brain, "model": model,
            "seconds": 0.8, "cost_eur": 0.0001, "notes": []}


def test_badge_shows_the_model_id_from_the_receipt(ui):
    link, _, win, _ = ui
    link.message.emit(answer(brain="local", model="qwen3.5:4b"))
    assert win.badge.text() == "local \u00b7 qwen3.5:4b"
    link.message.emit(answer())
    assert win.badge.text() == "cloud_fast \u00b7 claude-haiku-5-5-20261101"


def test_refusal_never_leaves_an_old_brain_on_the_badge(ui):
    link, _, win, _ = ui
    link.message.emit(answer())
    link.message.emit({"type": "refusal", "id": 2, "text": "Refused: work content never leaves", "notes": []})
    assert win.badge.text() == "no brain answered"


def test_tag_picker_defaults_to_personal_and_goes_with_the_question(ui):
    link, _, win, _ = ui
    assert win.tag.currentData() == "personal"
    typed(win, "what's the capital of France?")
    assert link.sent[-1] == {"type": "ask", "id": 1, "text": "what's the capital of France?", "tag": "personal"}
    win.tag.setCurrentIndex(win.tag.findData("work"))
    typed(win, "use the fast brain: summarise")
    assert link.sent[-1]["tag"] == "work"


def test_typed_stand_down_and_tray_call_the_same_function(ui, monkeypatch):
    link, ctl, win, tray = ui
    calls = []
    monkeypatch.setattr(ctl, "stand_down", lambda source="tray": calls.append(("down", source)))
    monkeypatch.setattr(ctl, "resume", lambda source="tray": calls.append(("resume", source)))
    tray.stand_down_action.trigger()
    typed(win, "Jarvis, stand down")
    win.standdown_btn.click()
    tray.resume_action.trigger()
    typed(win, "resume")
    assert calls == [("down", "tray"), ("down", "typed"), ("down", "window"),
                     ("resume", "tray"), ("resume", "typed")]
    assert not [m for m in link.sent if m["type"] == "ask"]  # never sent to a brain


def test_stand_down_is_sent_and_confirmed(ui):
    link, ctl, win, _ = ui
    typed(win, "stand down")
    assert link.sent[-1] == {"type": "stand_down", "source": "typed"}
    link.message.emit({"type": "stood_down", "reason": "stand down (typed)"})
    link.message.emit({"type": "status", "state": "idle", "stopped": True})
    QTest.qWait(controller_mod.ACK_MS + 200)
    assert not link.killed and ctl.stopped
    assert "stood down" in win.status_label.text()
    assert win.status_label.wordWrap()  # a narrow window wraps it instead of cutting it off
    assert "resume" in win.status_label.toolTip()


def test_no_confirmation_means_the_core_is_ended(ui):
    link, ctl, _, tray = ui
    ctl._ack.setInterval(100)
    tray.stand_down_action.trigger()
    QTest.qWait(300)
    assert link.killed and ctl.state == "offline"


def test_stand_down_with_no_link_ends_the_core_at_once(ui):
    link, ctl, _, tray = ui
    link.connected = False
    tray.stand_down_action.trigger()
    assert link.killed


def test_resume_restarts_a_dead_core(ui):
    link, ctl, _, tray = ui
    link.connected = False
    link.alive = False
    tray.resume_action.trigger()
    assert link.started == 1


def card_msg(cid="ab12cd34"):
    return {"type": "approval", "id": cid, "tool": "selftest.write_note", "tier": "ACT",
            "action": "Write a self-test note", "target": "C:\\data\\selftest",
            "data": "one fixed line of text, nothing of yours", "seconds": 60}


def test_card_shows_what_where_data_and_approve_sends_the_id(ui):
    link, _, win, _ = ui
    link.message.emit(card_msg())
    card = win.cards["ab12cd34"]
    texts = [w.text() for w in card.findChildren(type(win.badge))]
    assert "Write a self-test note" in texts and "C:\\data\\selftest" in texts
    assert "one fixed line of text, nothing of yours" in texts
    card.approve_btn.click()
    assert link.sent[-1] == {"type": "approve", "id": "ab12cd34"}
    assert not card.approve_btn.isEnabled() and not card.deny_btn.isEnabled()
    card.approve_btn.click()  # a second click does nothing
    assert [m["type"] for m in link.sent].count("approve") == 1


def test_card_deny_sends_deny(ui):
    link, _, win, _ = ui
    link.message.emit(card_msg("ffff0000"))
    win.cards["ffff0000"].deny_btn.click()
    assert link.sent[-1] == {"type": "deny", "id": "ffff0000"}


def test_stand_down_cancels_open_cards(ui):
    link, _, win, _ = ui
    link.message.emit(card_msg("11112222"))
    card = win.cards["11112222"]
    link.message.emit({"type": "approvals_cleared"})
    assert not card.open and not card.approve_btn.isEnabled()


def test_card_expires(ui):
    link, _, win, _ = ui
    msg = card_msg("33334444")
    msg["seconds"] = 1
    link.message.emit(msg)
    card = win.cards["33334444"]
    QTest.qWait(1300)
    assert not card.open and "Expired" in card.state.text()


def test_replies_are_plain_text_never_html(ui):
    link, _, win, _ = ui
    link.message.emit(dict(answer(), text="<b>bold</b><img src='http://x/y.png'>"))
    from app.window import Bubble
    bubble = win.findChildren(Bubble)[-1]
    from PySide6.QtCore import Qt
    assert bubble.body.textFormat() == Qt.TextFormat.PlainText


def test_meter_shows_month_spend(ui):
    link, _, win, _ = ui
    link.message.emit({"type": "meter", "spent": 2.5, "limit": 10})
    assert win.meter_label.text() == "EUR 2.50 of 10.00 this month"
    assert win.meter_bar.value() == 250


def test_status_line_states(ui):
    link, _, win, _ = ui
    for state, words in (("idle", "Idle"), ("thinking", "Thinking"), ("acting", "Acting"),
                         ("waiting", "Waiting for your OK")):
        link.message.emit({"type": "status", "state": state, "stopped": False})
        assert words in win.status_label.text()


def test_selftest_command_asks_for_an_act_card(ui):
    link, _, win, _ = ui
    typed(win, "/selftest slow")
    assert link.sent[-1] == {"type": "selftest", "slow": True, "tag": "personal"}


# ---------------------------------------------------------------- scrolling


def _fill(link, win, n=30):
    win.resize(700, 420)
    win.show()
    for _ in range(n):
        link.message.emit(answer())
    bar = win.scroll.verticalScrollBar()
    # Wait for Qt to lay the messages out (not a fixed sleep: that races on a busy machine).
    assert wait_for(lambda: bar.maximum() > 0 and bar.value() == bar.maximum(), 2000)


def test_new_messages_scroll_into_view(ui):
    link, _, win, _ = ui
    _fill(link, win)
    bar = win.scroll.verticalScrollBar()
    assert bar.maximum() > 0 and bar.value() == bar.maximum()
    link.message.emit({"type": "resumed"})  # status lines too
    link.message.emit(card_msg("aaaa0001"))  # and cards
    grown = bar.maximum()
    assert wait_for(lambda: bar.maximum() > grown - 1 and bar.value() == bar.maximum(), 2000)
    assert win.new_btn.isHidden()


def test_reading_older_messages_isnt_interrupted(ui):
    link, _, win, _ = ui
    _fill(link, win)
    bar = win.scroll.verticalScrollBar()
    bar.setValue(0)
    link.message.emit(answer())
    QTest.qWait(80)
    assert bar.value() == 0
    assert not win.new_btn.isHidden()
    win.new_btn.click()
    assert wait_for(lambda: bar.value() == bar.maximum(), 2000) and win.new_btn.isHidden()


def test_resumed_is_as_visible_as_stood_down_in_green(ui):
    from app.style import GREEN, STYLE
    link, _, win, _ = ui
    link.message.emit({"type": "resumed"})
    assert win.last_item.objectName() == "notice_ok" and win.last_item.text() == "Resumed."
    link.message.emit({"type": "stood_down", "reason": "x"})
    assert win.last_item.objectName() == "notice_stop"
    rule = STYLE.split("QLabel#notice_ok")[1].split("}")[0]
    stop = STYLE.split("QLabel#notice_stop")[1].split("}")[0]
    assert GREEN in rule and "font-weight: 600" in rule
    assert rule.split("font-size:")[1].split(";")[0] == stop.split("font-size:")[1].split(";")[0]


# ---------------------------------------------------------------- finished cards


def _buttons_gone(card):
    return card.approve_btn.isHidden() and card.deny_btn.isHidden()


def test_decided_cards_lose_their_buttons(ui):
    link, _, win, _ = ui
    for cid in ("c0000001", "c0000002", "c0000003", "c0000004"):
        msg = card_msg(cid)
        if cid == "c0000003":
            msg["seconds"] = 1
        link.message.emit(msg)
    cards = {cid: win.cards[cid] for cid in ("c0000001", "c0000002", "c0000003", "c0000004")}
    assert not any(_buttons_gone(c) for c in cards.values())  # open cards keep them
    cards["c0000001"].approve_btn.click()  # approved
    cards["c0000002"].deny_btn.click()  # denied
    QTest.qWait(1300)  # c0000003 expires
    link.message.emit({"type": "approvals_cleared"})  # c0000004 stood down
    for cid, card in cards.items():
        assert _buttons_gone(card), cid
    assert "Approved" in cards["c0000001"].state.text()
    assert "Denied" in cards["c0000002"].state.text()
    assert "Expired" in cards["c0000003"].state.text()
    assert "stand down" in cards["c0000004"].state.text()


# ---------------------------------------------------------------- look


def _contrast(a, b):
    def lum(hex_):
        rgb = [int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_base_font_is_bigger():
    from app import style
    assert style.BASE_PT >= 12
    assert f'font-size: {style.BASE_PT}pt' in style.STYLE.split("}")[0]


def test_spend_meter_bar_stands_out():
    from app import style
    assert _contrast(style.METER_FILL, style.METER_TRACK) >= 3.0  # the fill against its track
    assert _contrast(style.METER_TRACK, style.PANEL) >= 1.5  # the track against the header
    rule = style.STYLE.split("QProgressBar {")[1].split("}")[0]
    assert "min-height: 8px" in rule


def test_tag_picker_has_room(ui):
    _, _, win, _ = ui
    fm = win.tag.fontMetrics()
    assert win.tag.minimumSizeHint().width() >= fm.horizontalAdvance("personal") + 2 * fm.averageCharWidth() + 20


def test_message_bubbles_are_capped_on_a_wide_screen(ui):
    from app.window import Bubble
    link, _, win, _ = ui
    win.resize(1900, 900)
    win.show()
    win.input.setPlainText("a fairly long question " * 30)
    win.send()
    link.message.emit(dict(answer(), text="a fairly long answer " * 40))
    QTest.qWait(100)
    tom = [b for b in win.findChildren(Bubble) if b.objectName() == "bubble_tom"][-1]
    jarvis = [b for b in win.findChildren(Bubble) if b.objectName() == "bubble_jarvis"][-1]
    chars = tom.body.fontMetrics().averageCharWidth()
    assert tom.width() <= tom.cap <= 64 * chars + 40
    assert jarvis.width() <= jarvis.cap <= 88 * chars + 40
    assert tom.width() < win.width() * 0.45


def test_long_bubbles_use_their_reading_width_and_short_ones_stay_small(ui):
    from app.window import Bubble
    link, _, win, _ = ui
    win.resize(1900, 900)
    win.show()
    link.message.emit(dict(answer(), text="a fairly long answer " * 40))
    win.input.setPlainText("hi")
    win.send()
    QTest.qWait(100)
    jarvis = [b for b in win.findChildren(Bubble) if b.objectName() == "bubble_jarvis"][-1]
    tom = [b for b in win.findChildren(Bubble) if b.objectName() == "bubble_tom"][-1]
    assert jarvis.width() >= 0.9 * jarvis.cap
    assert tom.width() < 0.25 * tom.cap


def test_status_line_shows_warming(ui):
    link, ctl, win, _ = ui
    link.message.emit({"type": "status", "state": "warming", "stopped": False})
    assert win.status_label.text() == "Warming up the local brain..."
    link.message.emit({"type": "warmed", "ok": True,
                       "loaded": [{"brain": "local", "model": "qwen3.5:9b", "seconds": 41.2}]})
    assert "qwen3.5:9b" in win.last_item.text()


def test_false_claim_shows_a_warning_line_under_the_reply(ui):
    link, _, win, _ = ui
    msg = answer(brain="local", model="gemma4:12b")
    msg.update(text="I've set a timer for thirty minutes.", warning="No action was taken: no tool ran.")
    link.message.emit(msg)
    assert win.last_item.objectName() == "notice_stop"
    assert win.last_item.text() == "⚠ No action was taken: no tool ran."


def test_plain_answer_adds_no_warning_line(ui):
    link, _, win, _ = ui
    link.message.emit(answer())
    assert not win.last_item.objectName().startswith("notice")


def _notices(win):
    return [w.text() for w in win.findChildren(type(win.badge)) if w.objectName().startswith("notice_")]


def test_an_answer_from_memory_lists_its_notes(ui):
    link, _, win, _ = ui
    msg = answer(brain="local", model="gemma4:12b")
    msg["sources"] = [{"note": "kit.md", "headings": ["Networking"], "tag": "personal"},
                      {"note": "captures/2026-11-28-143012.md", "headings": [], "tag": "personal"}]
    link.message.emit(msg)
    from app.window import SourcesRow
    (row,) = win.findChildren(SourcesRow)
    assert row.text() == "From memory: kit.md (Networking), captures/2026-11-28-143012.md"


def test_an_answer_without_memory_lists_nothing(ui):
    link, _, win, _ = ui
    link.message.emit(answer())
    from app.window import SourcesRow
    assert not win.findChildren(SourcesRow)


def test_a_failed_remember_is_shown_loudly(ui):
    link, _, win, _ = ui
    link.message.emit({"type": "tool_result", "id": None, "tool": "memory.remember", "decision": "ran",
                       "message": "I did NOT remember that. Saving failed (disk full).", "receipt": None,
                       "confirmed": False, "loud": True})
    assert any(t.startswith("⚠ I did NOT remember that") for t in _notices(win))


def test_core_notices_reach_the_window(ui):
    link, _, win, _ = ui
    link.message.emit({"type": "notice", "kind": "info", "text": "Memory ready: 4 note(s), 51 chunk(s)."})
    assert "Memory ready: 4 note(s), 51 chunk(s)." in _notices(win)
