"""Galaxy tests, app side: the panel draws what the core sends, safely and cheaply. Headless (Qt offscreen)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtCore import QPointF, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QTextDocument  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from app.controller import Controller  # noqa: E402
from app.galaxy import FADE_SECONDS, GalaxyView, tooltip_text  # noqa: E402
from app.window import MainWindow, SourcesRow  # noqa: E402

from tests.test_app import FakeLink  # noqa: E402


# ---------------------------------------------------------------- the panel


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def sky(*stars, view="personal"):
    return {"type": "galaxy", "view": view, "stars": [
        {"id": i, "title": t, "tag": "personal", "folder": "notes", "x": x, "y": 0.0, "size": 3,
         "ring": False, "link": None} for i, t, x in stars]}


def test_a_title_made_of_html_shows_literally(qapp):
    title = "<b>bold</b><img src=x>"
    doc = QTextDocument()
    doc.setHtml(tooltip_text(title, "notes/<i>x</i>"))
    assert doc.toPlainText() == f"{title}\nnotes/<i>x</i>"
    row = SourcesRow([{"id": 1, "note": "<b>bold</b><img src=x> & co.md", "headings": [], "tag": "personal"}])
    assert row.buttons[0].text() == "<b>bold</b><img src=x> && co.md"  # '&&' draws as one '&'
    assert row.text() == "From memory: <b>bold</b><img src=x> & co.md"


def test_recall_lights_the_picked_stars_best_brightest_then_they_fade(qapp):
    clock = Clock()
    g = GalaxyView(clock=clock)
    g.set_stars(sky((1, "a", -0.5), (2, "b", 0.0), (3, "c", 0.5)))
    g.light({"type": "recall", "id": 9, "stars": [{"id": 2, "score": 0.8}, {"id": 1, "score": 0.7}]})
    assert g.glow_now(g.stars[2], clock.t) == 1.0
    assert 0 < g.glow_now(g.stars[1], clock.t) < 1.0 and g.glow_now(g.stars[3], clock.t) == 0
    clock.t += 30  # however long the brain takes, they stay lit
    assert g.glow_now(g.stars[2], clock.t) == 1.0
    g.answered(9)
    clock.t += FADE_SECONDS / 2
    assert 0.4 < g.glow_now(g.stars[2], clock.t) < 0.6
    clock.t += FADE_SECONDS
    assert g.glow_now(g.stars[2], clock.t) == 0


def test_a_new_star_is_born_and_a_forgotten_one_fades_out(qapp):
    clock = Clock()
    g = GalaxyView(clock=clock)
    g.set_stars(sky((1, "a", 0.0)))
    assert g.stars[1].born is None  # the first sky arrives without fanfare
    g.set_stars(sky((1, "a", 0.0), (2, "b", 0.3)))
    assert g.stars[2].born == clock.t and g.stars[1].born is None
    g.set_stars(sky((1, "a", 0.0)))
    assert g.stars[2].dying == clock.t
    clock.t += 5
    g._tick()
    assert 2 not in g.stars


def test_switching_tag_swaps_the_sky_without_animation(qapp):
    g = GalaxyView(clock=Clock())
    g.set_stars(sky((1, "a", 0.0), (5, "w", 0.4), view="work"))
    g.set_stars(sky((1, "a", 0.0), view="personal"))
    assert set(g.stars) == {1} and g.stars[1].born is None


def test_animation_stops_when_hidden_minimised_or_stood_down(qapp):
    g = GalaxyView(clock=Clock())
    g.resize(300, 300)
    g.show()
    g.set_stars(sky((1, "a", 0.0)))
    assert g.timer.isActive()
    g.set_stopped(True)
    assert not g.timer.isActive()
    g.set_stopped(False)
    assert g.timer.isActive()
    g.set_paused(True)
    assert not g.timer.isActive()
    g.set_paused(False)
    g.hide()
    assert not g.timer.isActive()


def test_idle_twinkle_runs_slow_and_animation_fast(qapp):
    from app.galaxy import BUSY_FPS, IDLE_FPS
    clock = Clock()
    g = GalaxyView(clock=clock)
    g.resize(300, 300)
    g.show()
    g.set_stars(sky((1, "a", 0.0)))
    assert g.timer.interval() == int(1000 / IDLE_FPS)
    g.set_stars(sky((1, "a", 0.0), (2, "b", 0.4)))  # a birth
    assert g.timer.interval() == int(1000 / BUSY_FPS)
    g.hide()


def test_clicking_a_star_asks_for_it_by_id(qapp):
    g = GalaxyView(clock=Clock())
    g.resize(300, 300)
    g.set_stars(sky((7, "a", 0.0)))
    got = []
    g.open_requested.connect(got.append)
    centre = g._to_screen(0.0, 0.0)
    from PySide6.QtTest import QTest
    QTest.mouseClick(g, Qt.MouseButton.LeftButton, pos=centre.toPoint())
    QTest.mouseClick(g, Qt.MouseButton.LeftButton, pos=(centre + QPointF(120, 120)).toPoint())
    assert got == [7]


@pytest.fixture
def win(qapp, tmp_path):
    link = FakeLink()
    ctl = Controller(link)
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    w = MainWindow(ctl, settings=settings)
    yield link, ctl, w, settings
    w.keep_in_tray = False
    w.close()


def test_the_panel_starts_shown_and_ctrl_g_hides_it_and_is_remembered(win, qapp, tmp_path):
    link, ctl, w, settings = win
    assert w.galaxy_panel.isVisibleTo(w) and w.galaxy_btn.isChecked()
    w.toggle_galaxy()
    assert not w.galaxy_panel.isVisibleTo(w)
    settings.sync()
    again = MainWindow(Controller(FakeLink()), settings=QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat))
    assert not again.galaxy_panel.isVisibleTo(again)
    again.keep_in_tray = False
    again.close()


def test_the_window_asks_for_its_tags_stars_and_sends_clicks_as_ids(win):
    link, ctl, w, _ = win
    w.tag.setCurrentIndex(w.tag.findData("work"))
    assert {"type": "view", "tag": "work"} in link.sent
    w.galaxy.open_requested.emit(3)
    assert link.sent[-1] == {"type": "open_note", "id": 3}
    w.galaxy.rearrange_requested.emit()
    assert link.sent[-1] == {"type": "rearrange"}


def test_clicking_a_source_pulses_its_star(win):
    link, ctl, w, _ = win
    link.message.emit(sky((4, "Kit", 0.0)))
    link.message.emit({"type": "recall", "id": 1, "stars": [{"id": 4, "score": 0.7}]})
    assert w.galaxy.stars[4].glow == 1.0
    link.message.emit({"type": "answer", "id": 1, "text": "The Fritzbox.", "brain": "local", "model": "m",
                       "seconds": 1, "cost_eur": 0, "notes": [],
                       "sources": [{"id": 4, "note": "kit.md", "headings": [], "tag": "personal"}]})
    assert w.galaxy.stars[4].fade_from is not None  # the answer is on screen: fading begins
    (row,) = w.findChildren(SourcesRow)
    row.buttons[0].click()
    assert w.galaxy.stars[4].pulse is not None


def test_a_driven_window_says_so_across_the_top(win):
    _, _, w, _ = win
    assert not w.test_banner.isVisibleTo(w)
    w.show_test_banner()
    assert w.test_banner.isVisibleTo(w) and w.test_banner.text() == "Test run: Claude Code is driving"
    assert w.test_banner.textFormat() == Qt.TextFormat.PlainText and "Test run" in w.windowTitle()
