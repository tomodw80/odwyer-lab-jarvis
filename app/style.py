"""Dark, calm, readable. Sizes are in points so Windows scaling (125% and up) scales everything."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap

BG = "#14161b"
PANEL = "#1b1e25"
RAISED = "#232731"
LINE = "#2e3340"
TEXT = "#e4e7ee"
MUTED = "#98a1b3"
ACCENT = "#7aa7f0"
GREEN = "#7cc493"
AMBER = "#e2b562"
RED = "#e0707a"

STATE_COLOURS = {"idle": GREEN, "thinking": ACCENT, "acting": AMBER, "waiting": AMBER,
                 "starting": MUTED, "warming": ACCENT, "offline": RED}

TAG_COLOURS = {"public": GREEN, "personal": ACCENT, "work": AMBER}

# Text sizes, in points. Tom reads this at 125% Windows scaling on a wide screen.
BASE_PT = 12
SMALL_PT = 10.5
STRONG_PT = 11.5
# The spend meter: a bright fill on a track that stands clear of the header.
METER_TRACK = "#3b4357"
METER_FILL = "#8db7ff"
# Bubble widths, in average characters: a comfortable reading line, never half the screen.
TOM_BUBBLE_CHARS = 60
JARVIS_BUBBLE_CHARS = 84

STYLE = f"""
* {{ font-family: "Segoe UI"; font-size: {BASE_PT}pt; color: {TEXT}; }}
QMainWindow, QWidget#root {{ background: {BG}; }}
QFrame#header, QFrame#composer {{ background: {PANEL}; border: none; }}
QFrame#header {{ border-bottom: 1px solid {LINE}; }}
QFrame#composer {{ border-top: 1px solid {LINE}; }}
QScrollArea, QWidget#transcript {{ background: {BG}; border: none; }}
QLabel#status {{ font-weight: 600; }}
QLabel#badge {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 8px; padding: 3px 9px;
               font-family: "Cascadia Mono", "Consolas", monospace; font-size: {SMALL_PT}pt; }}
QLabel#meter {{ color: {MUTED}; font-size: {SMALL_PT}pt; }}
QProgressBar {{ background: {METER_TRACK}; border: 1px solid #4b5469; border-radius: 4px;
                min-height: 8px; max-height: 8px; min-width: 140px; }}
QProgressBar::chunk {{ background: {METER_FILL}; border-radius: 3px; }}
QProgressBar[over="true"]::chunk {{ background: {RED}; }}

QFrame#bubble_tom {{ background: #24324a; border-radius: 10px; }}
QFrame#bubble_jarvis {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; }}
QFrame#bubble_refusal {{ background: #2e2618; border: 1px solid #5a4a2a; border-radius: 10px; }}
QLabel#body {{ font-size: {BASE_PT}pt; }}
QLabel#meta {{ color: {MUTED}; font-size: {SMALL_PT}pt; }}
QLabel#typing {{ color: {MUTED}; font-size: {STRONG_PT}pt; font-weight: 600; }}
QLabel#flagged {{ color: {RED}; background: #3a1f24; border-left: 3px solid {RED}; padding: 3px 7px;
                 font-size: {BASE_PT}pt; }}
QLabel#code {{ background: {BG}; border: 1px solid {LINE}; border-radius: 6px; padding: 6px 8px;
              font-family: "Cascadia Mono", "Consolas", monospace; font-size: {SMALL_PT}pt; }}
QLabel#notice_info {{ color: {MUTED}; font-size: {SMALL_PT}pt; }}
QLabel#notice_warn {{ color: {AMBER}; font-size: {SMALL_PT}pt; }}
QLabel#notice_stop {{ color: {RED}; font-size: {STRONG_PT}pt; font-weight: 600; }}
QLabel#notice_ok {{ color: {GREEN}; font-size: {STRONG_PT}pt; font-weight: 600; }}
QPushButton#newmsg {{ background: #2c3a55; border: 1px solid {ACCENT}; border-radius: 12px; padding: 4px 14px; }}

QFrame#card {{ background: {RAISED}; border: 1px solid {AMBER}; border-radius: 10px; }}
QFrame#card[done="true"] {{ border: 1px solid {LINE}; }}
QLabel#card_title {{ color: {AMBER}; font-weight: 600; }}
QLabel#card_key {{ color: {MUTED}; }}
QLabel#card_state {{ color: {MUTED}; font-size: {SMALL_PT}pt; }}

QPlainTextEdit {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 8px; padding: 6px; }}
QPlainTextEdit:focus {{ border: 1px solid {ACCENT}; }}
QComboBox {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 8px; padding: 7px 14px; }}
QComboBox::drop-down {{ width: 26px; border: none; }}
QComboBox QAbstractItemView {{ background: {RAISED}; border: 1px solid {LINE};
                               selection-background-color: #2c3a55; }}
QPushButton {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 8px; padding: 6px 14px; }}
QPushButton:hover {{ border: 1px solid {ACCENT}; }}
QPushButton:disabled {{ color: #5c6372; border: 1px solid {LINE}; }}
QPushButton#send {{ background: #2c3a55; }}
QPushButton#approve {{ background: #23402e; border: 1px solid {GREEN}; }}
QPushButton#deny {{ background: #3f2427; border: 1px solid {RED}; }}
QPushButton#standdown {{ background: #3f2427; border: 1px solid {RED}; font-weight: 600; }}
QScrollBar:vertical {{ background: {BG}; width: 10px; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QMenu {{ background: {PANEL}; border: 1px solid {LINE}; padding: 4px; }}
QMenu::item {{ padding: 5px 22px; }}
QMenu::item:selected {{ background: #2c3a55; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; }}
QLabel#test_banner {{ background: #5a3a12; color: #ffe2a8; border-bottom: 2px solid {AMBER};
                      font-size: {STRONG_PT}pt; font-weight: 700; padding: 8px; }}
QFrame#galaxy_panel {{ background: #06070b; border-left: 1px solid {LINE}; }}
QPushButton#galaxy_toggle:checked {{ background: #2c3a55; border: 1px solid {ACCENT}; }}
QPushButton#source {{ background: transparent; border: none; color: {ACCENT}; padding: 0 2px;
                      font-size: {SMALL_PT}pt; text-decoration: underline; }}
QPushButton#source:hover {{ color: {TEXT}; }}
"""


def make_icon(colour: str = ACCENT) -> QIcon:
    """A round 'J', drawn here so the repo needs no image files."""
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128):
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor(PANEL))
        p.setPen(QColor(colour))
        inset = max(1.0, size / 16)
        p.drawEllipse(QRectF(inset, inset, size - 2 * inset, size - 2 * inset))
        font = QFont("Segoe UI")
        font.setPixelSize(int(size * 0.62))
        font.setBold(True)
        p.setFont(font)
        p.drawText(QRectF(0, 0, size, size), Qt.AlignmentFlag.AlignCenter, "J")
        p.end()
        icon.addPixmap(pm)
    return icon
