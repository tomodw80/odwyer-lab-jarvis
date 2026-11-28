"""Start the Jarvis desktop app: python -m app (or scripts\\run-jarvis.ps1)."""

from __future__ import annotations

import sys

from PySide6.QtCore import QDir, QLockFile, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon

from app.controller import Controller
from app.link import CoreLink
from app.style import STYLE, make_icon
from app.tray import Tray
from app.window import MainWindow


def main() -> int:
    # Keep fractional scaling (125%, 150%) exact instead of rounding it to 100% or 200%.
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName("Jarvis")
    app.setWindowIcon(make_icon())
    app.setStyleSheet(STYLE)

    lock = QLockFile(QDir.temp().absoluteFilePath("jarvis-app.lock"))
    if not lock.tryLock(100):
        QMessageBox.information(None, "Jarvis", "Jarvis is already running. Look for the J in the tray.")
        return 0

    controller = Controller(CoreLink())
    window = MainWindow(controller)
    tray = None
    if QSystemTrayIcon.isSystemTrayAvailable():
        tray = Tray(controller, window)
        tray.show()
        app.setQuitOnLastWindowClosed(False)
    else:
        window.keep_in_tray = False
        app.aboutToQuit.connect(controller.shutdown)
    controller.start()
    window.show_and_raise()
    code = app.exec()
    lock.unlock()
    return code


if __name__ == "__main__":
    sys.exit(main())
