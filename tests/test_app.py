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


# ---------------------------------------------------------------- replies streaming in (Prompt 2.1)


def _stream(link, *sentences, brain="local", rid=7):
    link.message.emit({"type": "stream", "id": rid, "brain": brain})
    for n, s in enumerate(sentences, 1):
        msg = {"type": "sentence", "id": rid, "n": n, "unit": "text", "flagged": False, "speak": True}
        msg.update(s if isinstance(s, dict) else {"text": s})
        link.message.emit(msg)


def _done(link, rid=7, **kw):
    msg = {"type": "done", "id": rid, "result": "completed", "brain": "local", "model": "gemma4:e2b",
           "tokens_in": 10, "tokens_out": 5, "cost_eur": 0.0, "estimated": False, "seconds": 2.4,
           "first_seconds": 0.6, "stop_seconds": None, "sentences": 2, "flagged": 0, "notes": [],
           "warning": None, "sources": [], "error": None}
    msg.update(kw)
    link.message.emit(msg)


def test_typing_indicator_until_the_first_sentence_and_brain_name_at_once(ui):
    from app.window import StreamBubble
    link, _, win, _ = ui
    _stream(link)
    (bubble,) = win.findChildren(StreamBubble)
    assert bubble.typing is not None and bubble.typing.text().startswith("●")
    assert bubble.meta.text() == "local · answering…" and win.badge.text() == "local · answering…"
    link.message.emit({"type": "sentence", "id": 7, "n": 1, "text": "Good morning, sir. ", "unit": "text",
                       "flagged": False, "speak": True})
    assert bubble.typing is None and bubble.text() == "Good morning, sir."


def test_sentences_fill_the_same_bubble_then_the_receipt_completes_it(ui):
    from app.window import StreamBubble
    link, _, win, _ = ui
    _stream(link, "First. ", "Second.")
    _done(link)
    (bubble,) = win.findChildren(StreamBubble)  # one bubble, not one per sentence
    assert bubble.text() == "First. Second." and bubble.finished
    assert bubble.meta.text() == "local · gemma4:e2b · 2.4 s"
    assert win.badge.text() == "local · gemma4:e2b"  # law 2: the model id from the reply


def test_a_flagged_sentence_is_never_shown_as_plain_text(ui):
    from app.window import StreamBubble
    link, _, win, _ = ui
    _stream(link, "Right away. ", {"text": "I've set a timer. ", "flagged": True, "speak": False}, "Enjoy.")
    (bubble,) = win.findChildren(StreamBubble)
    kinds = [(k, lab.objectName()) for k, lab, _ in bubble.segments]
    assert kinds == [("text", "body"), ("flagged", "flagged"), ("text", "body")]
    plain = " ".join(lab.text() for k, lab, _ in bubble.segments if k == "text")
    assert "timer" not in plain
    flagged = bubble.segments[1][1].text()
    assert flagged.startswith("⚠ I've set a timer.") and "no tool ran" in flagged


def test_code_arrives_as_one_block(ui):
    from app.window import StreamBubble
    link, _, win, _ = ui
    _stream(link, "Try:\n", {"text": "```py\nx = 1\n```\n", "unit": "code", "speak": False})
    (bubble,) = win.findChildren(StreamBubble)
    assert bubble.segments[-1][0] == "code" and bubble.segments[-1][1].text() == "```py\nx = 1\n```"


def test_a_stopped_reply_says_so_and_cost_is_marked_estimated(ui):
    from app.window import StreamBubble
    link, _, win, _ = ui
    _stream(link, "Once upon a time. ", brain="cloud_smart")
    _done(link, result="stopped", brain="cloud_smart", model="claude-opus-5-5", cost_eur=0.0123, estimated=True)
    (bubble,) = win.findChildren(StreamBubble)
    assert bubble.meta.text().endswith("EUR 0.0123 (estimated, stopped early) · stopped")


def test_a_cancelled_reply_says_why(ui):
    from app.window import StreamBubble
    link, _, win, _ = ui
    _stream(link, "Long story. ")
    _done(link, result="cancelled")
    (bubble,) = win.findChildren(StreamBubble)
    assert bubble.meta.text().endswith("cancelled: you sent a new message")


def test_the_galaxy_glow_ends_with_the_reply(ui, monkeypatch):
    link, _, win, _ = ui
    ended = []
    monkeypatch.setattr(win.galaxy, "answered", ended.append)
    _stream(link, "Lit. ")
    assert ended == []  # still glowing while the reply streams
    _done(link)
    assert ended == [7]


# ---------------------------------------------------------------- drafts: words dimmed until checked


def _draft(link, text, rid=7):
    link.message.emit({"type": "draft", "id": rid, "text": text})


def _sentence(link, text, rid=7, **kw):
    msg = {"type": "sentence", "id": rid, "n": 1, "text": text, "unit": "text", "flagged": False, "speak": True}
    msg.update(kw)
    link.message.emit(msg)


def test_words_show_dimmed_until_their_sentence_is_checked(ui):
    from app.style import MUTED
    from app.window import StreamBubble
    link, _, win, _ = ui
    _stream(link)
    (bubble,) = win.findChildren(StreamBubble)
    _draft(link, "Good morn")
    assert bubble.typing is None  # the indicator goes with the first word
    label = bubble.segments[-1][1]
    assert f'color:{MUTED};">Good morn</span>' in label.text() and bubble.text() == ""
    _draft(link, "ing, sir. It's")
    _sentence(link, "Good morning, sir. ")
    shown = label.text()
    assert "Good morning, sir. " in shown and f'color:{MUTED};">It&#x27;s</span>' in shown
    assert bubble.text() == "Good morning, sir." and bubble.draft_text() == "It's"


def test_a_sentence_that_fails_turns_flagged_the_moment_it_completes(ui):
    from app.window import StreamBubble
    link, _, win, _ = ui
    _stream(link)
    (bubble,) = win.findChildren(StreamBubble)
    _draft(link, "Right. ")
    _sentence(link, "Right. ")
    _draft(link, "I've set a timer. Enjoy")
    _sentence(link, "I've set a timer. ", flagged=True, speak=False)
    kinds = [k for k, _, _ in bubble.segments]
    assert kinds == ["flagged"] or kinds[:2] == ["text", "flagged"]
    plain = [lab.text() for k, lab, _ in bubble.segments if k == "text"]
    assert not any("timer" in t for t in plain)  # never left as ordinary text
    assert bubble.segments[-1][0] == "text" and "Enjoy" in bubble.segments[-1][1].text()  # the draft moves on


def test_draft_text_is_escaped_never_rendered_as_markup(ui):
    from app.window import StreamBubble
    link, _, win, _ = ui
    _stream(link)
    _draft(link, "<b>bold</b> <img src='http://x/y.png'>")
    (bubble,) = win.findChildren(StreamBubble)
    shown = bubble.segments[-1][1].text()
    assert "<b>" not in shown and "<img" not in shown and "&lt;b&gt;bold&lt;/b&gt;" in shown


def test_unchecked_words_are_not_left_on_screen_when_the_reply_ends(ui):
    from app.window import StreamBubble
    link, _, win, _ = ui
    _stream(link)
    _draft(link, "Checked. Never fini")
    _sentence(link, "Checked. ")
    _done(link, result="stopped")
    (bubble,) = win.findChildren(StreamBubble)
    assert bubble.text() == "Checked." and bubble.draft_text() == ""
    assert "Never" not in bubble.segments[-1][1].text()
