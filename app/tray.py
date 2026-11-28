"""The tray icon: Open, Stand down, Resume, Start with Windows, Quit."""

from __future__ import annotations

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from app import startup
from app.style import ACCENT, AMBER, RED, make_icon
from app.window import STATE_TEXT


class Tray(QSystemTrayIcon):
    def __init__(self, controller, window):
        super().__init__(make_icon())
        self.controller = controller
        self.window = window
        window.tray = self
        self._icons = {"normal": make_icon(ACCENT), "busy": make_icon(AMBER), "stopped": make_icon(RED)}

        menu = QMenu()
        self.open_action = QAction("Open", menu)
        self.stand_down_action = QAction("Stand down", menu)
        self.resume_action = QAction("Resume", menu)
        self.startup_action = QAction("Start with Windows", menu, checkable=True)
        self.quit_action = QAction("Quit", menu)
        menu.addAction(self.open_action)
        menu.addSeparator()
        menu.addAction(self.stand_down_action)
        menu.addAction(self.resume_action)
        menu.addSeparator()
        menu.addAction(self.startup_action)
        menu.addSeparator()
        menu.addAction(self.quit_action)
        self.setContextMenu(menu)
        self._menu = menu

        self.open_action.triggered.connect(window.show_and_raise)
        # The same functions typed "stand down" / "resume" call (law 6).
        self.stand_down_action.triggered.connect(lambda: self.controller.stand_down("tray"))
        self.resume_action.triggered.connect(lambda: self.controller.resume("tray"))
        self.quit_action.triggered.connect(self.quit)
        try:
            self.startup_action.setChecked(startup.is_enabled())
        except Exception:  # noqa: BLE001 - no APPDATA: leave it off
            self.startup_action.setChecked(False)
        self.startup_action.toggled.connect(self._toggle_startup)
        self.activated.connect(self._activated)
        controller.status.connect(self._show_state)
        self._show_state(controller.state, controller.stopped)

    def _activated(self, reason) -> None:
        if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
            self.window.show_and_raise()

    def _show_state(self, state: str, stopped: bool) -> None:
        if stopped or state == "offline":
            key = "stopped"
        elif state in ("thinking", "acting", "waiting", "warming"):
            key = "busy"
        else:
            key = "normal"
        self.setIcon(self._icons[key])
        self.setToolTip(f"Jarvis: {STATE_TEXT.get(state, state)}" + (" (stood down)" if stopped else ""))

    def _toggle_startup(self, on: bool) -> None:
        try:
            if on:
                startup.enable()
                self.window.add_notice("Jarvis will start when you sign in to Windows.", "info")
            else:
                removed = startup.disable()
                self.window.add_notice("Jarvis won't start with Windows any more." if removed
                                       else "Jarvis wasn't set to start with Windows.", "info")
        except Exception as exc:  # noqa: BLE001
            self.startup_action.blockSignals(True)
            self.startup_action.setChecked(startup.is_enabled())
            self.startup_action.blockSignals(False)
            self.window.add_notice(f"Couldn't change Start with Windows: {exc}", "warn")

    def quit(self) -> None:
        self.controller.shutdown()
        self.window.keep_in_tray = False
        self.hide()
        QApplication.quit()
