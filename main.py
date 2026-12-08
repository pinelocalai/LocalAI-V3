from __future__ import annotations

import os
import sys


def setup_runtime_environment() -> None:
    try:
        import faulthandler
        from pathlib import Path
        crash_log = Path(__file__).resolve().parent / "data" / "crash.log"
        crash_log.parent.mkdir(parents=True, exist_ok=True)
        crash_fp = open(crash_log, "a", encoding="utf-8")
        faulthandler.enable(file=crash_fp)
    except Exception:
        pass

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    cpu_count = os.cpu_count() or 8

    os.environ.setdefault("OMP_NUM_THREADS", str(cpu_count))
    os.environ.setdefault("MKL_NUM_THREADS", str(cpu_count))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(cpu_count))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(cpu_count))


def main() -> int:
    setup_runtime_environment()

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow

    if hasattr(Qt.ApplicationAttribute, "AA_UseHighDpiPixmaps"):
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # Set crisp ClearType font for Chinese and English UI elements
    default_font = QFont("Microsoft YaHei UI", 10)
    default_font.setStyleHint(QFont.StyleHint.SansSerif)
    default_font.setHintingPreference(QFont.HintingPreference.PreferFullHinting)
    app.setFont(default_font)

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())