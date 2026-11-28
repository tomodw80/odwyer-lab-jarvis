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
def ui(qapp):
    link = FakeLink()
    ctl = Controller(link)
    win = MainWindow(ctl)
    tray = Tray(ctl, win)
    yield link, ctl, win, tray
    win.keep_in_tray = False
    win.close()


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
    QTest.qWait(80)


def test_new_messages_scroll_into_view(ui):
    link, _, win, _ = ui
    _fill(link, win)
    bar = win.scroll.verticalScrollBar()
    assert bar.maximum() > 0 and bar.value() == bar.maximum()
    link.message.emit({"type": "resumed"})  # status lines too
    link.message.emit(card_msg("aaaa0001"))  # and cards
    QTest.qWait(80)
    assert bar.value() == bar.maximum()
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
    QTest.qWait(80)
    assert bar.value() == bar.maximum() and win.new_btn.isHidden()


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
