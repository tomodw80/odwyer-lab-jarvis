"""The galaxy panel: Tom's notes as stars, drawn with QPainter.

The core decides where the stars are (core/galaxy.py); this only draws them and reports clicks.
  - colour by tag (TAG_COLOURS), size by chunk count, a faint line to a close neighbour
  - stars recall picked glow as soon as the "recall" message arrives, before the brain replies;
    the best match brightest. They stay lit until the answer is on screen, then fade over
    FADE_SECONDS. The glow is the receipt (law 1): only notes really given to the brain light up.
  - a new note is born with a short burst; a forgotten one fades out; a note with chunks the
    injection guard withheld wears a thin red ring
  - hover shows the title and folder, as plain text (titles are data, law 4); click asks the core
    to open that note by id; right-click offers Rearrange

Cheap on purpose: the background is drawn once per size into a pixmap, idle twinkling repaints
at IDLE_FPS, and the timer stops entirely while minimised, hidden or stood down.
"""

from __future__ import annotations

import html
import math
import random
import time
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QPainter, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import QMenu, QToolTip, QWidget

from app.style import MUTED, RED, TAG_COLOURS

FADE_SECONDS = 10.0
BIRTH_SECONDS = 1.6
DEATH_SECONDS = 1.6
PULSE_SECONDS = 1.8
IDLE_FPS = 8
BUSY_FPS = 30
MARGIN = 34
SKY_TOP, SKY_BOTTOM = "#0b0d14", "#06070b"
DUST = 150  # faint background stars
TWINKLERS = 18  # how many of those twinkle


def tooltip_text(title: str, folder: str) -> str:
    """Rich text that shows the title and folder literally, whatever characters they hold.

    Qt renders a tooltip as HTML when it looks like HTML, so a note titled "<b>x</b>" would come
    out bold. Escaping every character and wrapping it ourselves means it always reads as typed."""
    return (f"<qt><b>{html.escape(title, quote=True)}</b><br/>"
            f"<span style='color:{MUTED}'>{html.escape(folder, quote=True)}</span></qt>")


@dataclass
class Star:
    id: int
    title: str
    tag: str
    folder: str
    x: float
    y: float
    size: int
    ring: bool
    link: int | None
    born: float | None = None  # birth animation start
    dying: float | None = None  # fade-out start
    glow: float = 0.0  # brightness while lit, 0..1
    fade_from: float | None = None  # when the glow started fading
    pulse: float | None = None

    @property
    def radius(self) -> float:
        return 2.2 + 1.1 * math.sqrt(max(1, self.size))


class GalaxyView(QWidget):
    open_requested = Signal(int)
    rearrange_requested = Signal()

    def __init__(self, parent=None, clock=time.monotonic):
        super().__init__(parent)
        self.setObjectName("galaxy")
        self.setMouseTracking(True)
        self.setMinimumWidth(220)
        self.clock = clock
        self.stars: dict[int, Star] = {}
        self.view: str | None = None
        self.lit_for = None  # the question id whose notes are lit
        self.stopped = False  # stood down
        self.paused = False  # window minimised
        self._bg: QPixmap | None = None
        self._twinkle: list[tuple[float, float, float, float]] = []
        self._hover: int | None = None
        self.frames = 0  # paint count, for the CPU check
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

    # -- what the core says ------------------------------------------------

    def set_stars(self, msg: dict) -> None:
        now = self.clock()
        incoming = {int(s["id"]): s for s in msg.get("stars") or []}
        same_sky = self.view == msg.get("view") and bool(self.stars)
        if not same_sky:  # first sky, or the conversation tag changed: no births or deaths
            old = self.stars
            self.stars = {}
            for sid, s in incoming.items():
                self.stars[sid] = self._star(s)
                if sid in old:
                    self.stars[sid].glow, self.stars[sid].fade_from = old[sid].glow, old[sid].fade_from
        else:
            for sid, star in self.stars.items():
                if sid not in incoming and star.dying is None:
                    star.dying = now
            for sid, s in incoming.items():
                if sid in self.stars and self.stars[sid].dying is None:
                    keep = self.stars[sid]
                    fresh = self._star(s)
                    fresh.glow, fresh.fade_from, fresh.pulse, fresh.born = keep.glow, keep.fade_from, keep.pulse, keep.born
                    self.stars[sid] = fresh
                else:
                    fresh = self._star(s)
                    fresh.born = now
                    self.stars[sid] = fresh
        self.view = msg.get("view")
        self._wake()

    @staticmethod
    def _star(s: dict) -> Star:
        return Star(int(s["id"]), str(s.get("title") or ""), str(s.get("tag") or "personal"),
                    str(s.get("folder") or ""), float(s.get("x") or 0), float(s.get("y") or 0),
                    int(s.get("size") or 1), bool(s.get("ring")),
                    int(s["link"]) if s.get("link") is not None else None)

    def light(self, msg: dict) -> None:
        """Recall picked these notes for the question being answered: light them now."""
        picks = [(int(p["id"]), float(p.get("score") or 0)) for p in msg.get("stars") or []]
        for star in self.stars.values():
            star.glow, star.fade_from = 0.0, None
        if picks:
            best = max(score for _, score in picks) or 1.0
            for sid, score in picks:
                if sid in self.stars:
                    # Best match full brightness; the rest dimmer the further behind they are.
                    self.stars[sid].glow = max(0.35, min(1.0, (score / best) ** 6))
        self.lit_for = msg.get("id")
        self._wake()

    def answered(self, ask_id=None) -> None:
        """The answer (or a refusal) is on screen: start the fade."""
        now = self.clock()
        for star in self.stars.values():
            if star.glow > 0 and star.fade_from is None:
                star.fade_from = now
        self._wake()

    def pulse(self, note_id) -> None:
        star = self.stars.get(int(note_id))
        if star is not None:
            star.pulse = self.clock()
            self._wake()

    def set_stopped(self, stopped: bool) -> None:
        """Stood down: nothing moves. The lit notes' answer was dropped, so they go dark."""
        self.stopped = stopped
        if stopped:
            for star in self.stars.values():
                star.glow, star.fade_from, star.pulse, star.born = 0.0, None, None, None
            self.stars = {k: v for k, v in self.stars.items() if v.dying is None}
        self._wake()

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        self._wake()

    # -- animation ---------------------------------------------------------

    def glow_now(self, star: Star, now: float) -> float:
        if star.glow <= 0:
            return 0.0
        if star.fade_from is None:
            return star.glow
        left = 1.0 - (now - star.fade_from) / FADE_SECONDS
        return star.glow * max(0.0, left)

    def busy(self, now: float) -> bool:
        """Something is moving beyond the idle twinkle."""
        for s in self.stars.values():
            # A lit star waiting for its answer is still, so it doesn't count; a fading one does.
            if (s.glow > 0 and s.fade_from is not None and now - s.fade_from < FADE_SECONDS) \
                    or (s.born is not None and now - s.born < BIRTH_SECONDS) \
                    or s.dying is not None \
                    or (s.pulse is not None and now - s.pulse < PULSE_SECONDS):
                return True
        return False

    def _can_animate(self) -> bool:
        win = self.window()
        return (self.isVisible() and not self.stopped and not self.paused
                and not (win is not None and win.isMinimized()))

    def _wake(self) -> None:
        if not self._can_animate():
            self.timer.stop()
            self.update()  # one still frame, then nothing
            return
        interval = int(1000 / (BUSY_FPS if self.busy(self.clock()) else IDLE_FPS))
        if not self.timer.isActive() or self.timer.interval() != interval:
            self.timer.start(interval)
        self.update()

    def _tick(self) -> None:
        now = self.clock()
        for sid in [k for k, s in self.stars.items() if s.dying is not None and now - s.dying >= DEATH_SECONDS]:
            del self.stars[sid]
        for s in self.stars.values():
            if s.glow > 0 and s.fade_from is not None and now - s.fade_from >= FADE_SECONDS:
                s.glow, s.fade_from = 0.0, None
            if s.born is not None and now - s.born >= BIRTH_SECONDS:
                s.born = None
            if s.pulse is not None and now - s.pulse >= PULSE_SECONDS:
                s.pulse = None
        self._wake()

    def showEvent(self, event):  # noqa: N802 - Qt name
        super().showEvent(event)
        self._wake()

    def hideEvent(self, event):  # noqa: N802 - Qt name
        super().hideEvent(event)
        self.timer.stop()

    # -- geometry ----------------------------------------------------------

    def _to_screen(self, x: float, y: float) -> QPointF:
        w, h = self.width(), self.height()
        span = max(10.0, min(w, h) / 2 - MARGIN)
        return QPointF(w / 2 + x * span, h / 2 - y * span)

    def star_at(self, pos) -> Star | None:
        best, best_d = None, 1e9
        for s in self.stars.values():
            if s.dying is not None:
                continue
            p = self._to_screen(s.x, s.y)
            d = math.hypot(p.x() - pos.x(), p.y() - pos.y())
            if d <= s.radius + 6 and d < best_d:
                best, best_d = s, d
        return best

    # -- painting ----------------------------------------------------------

    def resizeEvent(self, event):  # noqa: N802 - Qt name
        super().resizeEvent(event)
        self._bg = None

    def _background(self) -> QPixmap:
        """The sky, drawn once per size: a deep gradient, faint nebula wash and dust."""
        if self._bg is not None and self._bg.size() == self.size():
            return self._bg
        pm = QPixmap(self.size())
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        g = QRadialGradient(QPointF(w * 0.45, h * 0.42), max(w, h) * 0.8)
        g.setColorAt(0.0, QColor(SKY_TOP))
        g.setColorAt(1.0, QColor(SKY_BOTTOM))
        p.fillRect(self.rect(), g)
        rng = random.Random(1729)  # the same sky every time
        for colour, cx, cy, r in (("#2a3a6a", 0.3, 0.35, 0.55), ("#3a2a55", 0.72, 0.62, 0.45),
                                  ("#1f4a4a", 0.55, 0.85, 0.35)):
            neb = QRadialGradient(QPointF(w * cx, h * cy), max(w, h) * r)
            c = QColor(colour)
            c.setAlpha(46)
            neb.setColorAt(0.0, c)
            c2 = QColor(colour)
            c2.setAlpha(0)
            neb.setColorAt(1.0, c2)
            p.fillRect(self.rect(), neb)
        p.setPen(Qt.PenStyle.NoPen)
        self._twinkle = []
        for i in range(DUST):
            x, y = rng.random() * w, rng.random() * h
            a = rng.uniform(25, 110)
            r = rng.choice((0.6, 0.8, 1.0, 1.3))
            if i < TWINKLERS:
                self._twinkle.append((x, y, r + 0.3, rng.uniform(0, 2 * math.pi)))
                continue
            p.setBrush(QColor(220, 228, 255, int(a)))
            p.drawEllipse(QPointF(x, y), r, r)
        p.end()
        self._bg = pm
        return pm

    def paintEvent(self, event):  # noqa: N802 - Qt name
        self.frames += 1
        now = self.clock()
        p = QPainter(self)
        p.drawPixmap(0, 0, self._background())
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        moving = self._can_animate()

        # twinkling dust
        p.setPen(Qt.PenStyle.NoPen)
        for x, y, r, phase in self._twinkle:
            a = 70 + 60 * math.sin(now * 1.7 + phase) if moving else 90
            p.setBrush(QColor(235, 240, 255, int(max(0, a))))
            p.drawEllipse(QPointF(x, y), r, r)

        if not self.stars:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No notes yet")
            p.end()
            return

        # constellation lines
        for s in self.stars.values():
            other = self.stars.get(s.link) if s.link is not None else None
            if other is None:
                continue
            alpha = 38 * self._presence(s, now) * self._presence(other, now)
            pen = QPen(QColor(170, 190, 255, int(alpha)))
            pen.setWidthF(1.0)
            p.setPen(pen)
            p.drawLine(self._to_screen(s.x, s.y), self._to_screen(other.x, other.y))

        # stars, dimmest first so the lit ones sit on top
        for s in sorted(self.stars.values(), key=lambda st: self.glow_now(st, now)):
            self._draw_star(p, s, now)
        p.end()

    def _presence(self, s: Star, now: float) -> float:
        """0..1: how much of the star is there (being born or fading out)."""
        if s.dying is not None:
            return max(0.0, 1.0 - (now - s.dying) / DEATH_SECONDS)
        if s.born is not None:
            return min(1.0, (now - s.born) / (BIRTH_SECONDS * 0.6))
        return 1.0

    def _draw_star(self, p: QPainter, s: Star, now: float) -> None:
        c = self._to_screen(s.x, s.y)
        base = QColor(TAG_COLOURS.get(s.tag, MUTED))
        presence = self._presence(s, now)
        glow = self.glow_now(s, now)
        r = s.radius * (0.4 + 0.6 * presence)

        if glow > 0:  # the receipt: a bright halo around notes the brain was given
            halo = QRadialGradient(c, r * (4.5 + 3.5 * glow))
            hc = QColor(base)
            hc.setAlpha(int(200 * glow))
            halo.setColorAt(0.0, hc)
            hc2 = QColor(base)
            hc2.setAlpha(0)
            halo.setColorAt(1.0, hc2)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(halo)
            p.drawEllipse(c, r * (4.5 + 3.5 * glow), r * (4.5 + 3.5 * glow))

        if s.born is not None:  # birth: an expanding ring of light
            t = (now - s.born) / BIRTH_SECONDS
            if t < 1:
                pen = QPen(QColor(255, 255, 255, int(220 * (1 - t))))
                pen.setWidthF(2.0)
                p.setPen(pen)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(c, r + 30 * t, r + 30 * t)

        if s.pulse is not None:  # Tom clicked this note's source under an answer
            t = (now - s.pulse) / PULSE_SECONDS
            for k in (0.0, 0.35):
                tt = t - k
                if 0 <= tt < 0.65:
                    q = tt / 0.65
                    pen = QPen(QColor(base.red(), base.green(), base.blue(), int(230 * (1 - q))))
                    pen.setWidthF(2.0)
                    p.setPen(pen)
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawEllipse(c, r + 4 + 22 * q, r + 4 + 22 * q)

        # the star itself: a soft rim and a bright core
        core = QRadialGradient(c, r * 1.6)
        bright = QColor(base).lighter(int(130 + 70 * glow))
        bright.setAlpha(int(255 * presence))
        mid = QColor(base)
        mid.setAlpha(int((150 + 100 * glow) * presence))
        edge = QColor(base)
        edge.setAlpha(0)
        core.setColorAt(0.0, QColor(255, 255, 255, int(255 * presence)))
        core.setColorAt(0.25, bright)
        core.setColorAt(0.6, mid)
        core.setColorAt(1.0, edge)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(core)
        p.drawEllipse(c, r * 1.6, r * 1.6)

        if s.ring:  # the injection guard withheld some of this note (law 4)
            pen = QPen(QColor(RED))
            pen.setWidthF(1.2)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(c, r * 1.6 + 3, r * 1.6 + 3)

        if self._hover == s.id:
            pen = QPen(QColor(255, 255, 255, 120))
            pen.setWidthF(1.0)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(c, r * 1.6 + 6, r * 1.6 + 6)

    # -- mouse -------------------------------------------------------------

    def mouseMoveEvent(self, event):  # noqa: N802 - Qt name
        star = self.star_at(event.position())
        sid = star.id if star else None
        if sid != self._hover:
            self._hover = sid
            self.setCursor(Qt.CursorShape.PointingHandCursor if star else Qt.CursorShape.ArrowCursor)
            self.update()
        if star:
            QToolTip.showText(event.globalPosition().toPoint(), tooltip_text(star.title, star.folder), self)
        else:
            QToolTip.hideText()

    def leaveEvent(self, event):  # noqa: N802 - Qt name
        self._hover = None
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event):  # noqa: N802 - Qt name
        if event.button() == Qt.MouseButton.LeftButton:
            star = self.star_at(event.position())
            if star is not None:
                self.open_requested.emit(star.id)
                return
        super().mousePressEvent(event)

    def contextMenuEvent(self, event):  # noqa: N802 - Qt name
        menu = QMenu(self)
        act = QAction("Rearrange", menu)
        act.setToolTip("Lay every star out again from scratch")
        act.triggered.connect(self.rearrange_requested.emit)
        menu.addAction(act)
        menu.exec(event.globalPos())
