"""실행: python -m photostory"""
from __future__ import annotations

import logging
import sys


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    from PySide6.QtWidgets import QApplication

    from .app.main_window import MainWindow
    from .app.settings import AppSettings
    from .app.style import set_scale

    app = QApplication(sys.argv)
    app.setApplicationName("PhotoStory")
    settings = AppSettings.load()
    set_scale(app, settings.ui_scale)        # 화면을 만들기 전에 (모니터 크기에 맞춘 글자·버튼 크기)
    w = MainWindow(settings=settings)
    w.showMaximized()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
