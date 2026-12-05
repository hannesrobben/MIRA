"""MIRA GUI (``mira.gui``; design ``docs/gui/DESIGN.md``, approved 2026-12-05).

Optional: extra ``[gui]`` (PySide6, pyqtgraph) plus the shared blocks ``nfqt`` (repository
``Code/nfqt``). ``import mira`` never imports this package or Qt. Start with ``mira-gui`` or
``python -m mira.gui``.
"""

__all__ = ["main"]


def main(argv=None) -> int:
    """Start the GUI (imports Qt only when called)."""
    from .app import main as _main

    return _main(argv)
