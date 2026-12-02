"""Application entry point for AntiFakeHiRes."""

from __future__ import annotations

import sys
from PySide6.QtWidgets import QApplication

from antifakehires.gui.main_window import MainWindow
from antifakehires.gui.theme import DARK_STYLESHEET


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv if argv is None else argv)
    app = QApplication(args)
    app.setApplicationName("AntiFakeHiRes")
    app.setStyleSheet(DARK_STYLESHEET)

    initial_paths = args[1:] if len(args) > 1 else None
    window = MainWindow(initial_paths=initial_paths)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
