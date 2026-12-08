import sys
import traceback
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from PySide6.QtWidgets import QApplication
    from unittest.mock import MagicMock
    from ui.main_window import MainWindow

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    win = MainWindow()
    mock_runtime = MagicMock()
    mock_runtime.response_language = "en"
    win.runtime = mock_runtime

    print("[TEST] Calling _start_live_chat...")
    win._start_live_chat()
    print("[TEST] live_dialog:", win.live_dialog)
    print("[TEST] live_chat_active:", win.live_chat_active)

    if win.live_dialog:
        print("[TEST] Closing dialog...")
        win.live_dialog.close()
        for _ in range(30):
            app.processEvents()
        print("[TEST] After close: live_dialog is", win.live_dialog)

    print("[TEST] SUCCESS!")
    import os
    os._exit(0)
except Exception as e:
    print("[TEST] EXCEPTION:", e)
    traceback.print_exc()
    import os
    os._exit(1)
