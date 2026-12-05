"""MIRA GUI tests: offscreen, skipped without PySide6 / pyqtgraph / pytest-qt / nfqt (MI-91)."""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # test_deviation helpers

for _module in ("PySide6", "pyqtgraph", "pytestqt", "nfqt"):
    try:
        __import__(_module)
    except ImportError:
        collect_ignore_glob = ["test_*qt*.py", "test_panel*.py", "test_window*.py"]
        break
