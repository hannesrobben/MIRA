"""Main window of the MIRA GUI (MI-91; design ``docs/gui/DESIGN.md``).

One window (decision M-G7): tabs Deviation | Registration | Surface in the centre, a browser dock for an
``experiment.h5`` (layer groups and tile captures, read-only), the log dock and the status bar
with the operator. Built on ``nfqt.app.AppWindow``.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QMessageBox, QPushButton, QTabWidget, QVBoxLayout,
                               QWidget)

from nfqt.app import AppWindow

from .data import layer_context, list_layer_groups, load_height_map, load_layer, load_target
from .panels.deviation import DeviationViewer
from .panels.registration import RegistrationInspector
from .panels.surface import SurfacePanel

__all__ = ["APP_NAME", "MiraWindow", "BrowserPanel", "main"]

APP_NAME = "mira-gui"
ROLE = Qt.UserRole + 1


class BrowserPanel(QWidget):
    """Layer groups and tile captures of an experiment file, read-only."""

    def __init__(self, window: "MiraWindow", parent: QWidget | None = None):
        super().__init__(parent)
        self.window = window
        self.path: Path | None = None
        self.groups = QListWidget(self)
        self.tiles = QListWidget(self)
        self.tiles.setSelectionMode(QListWidget.ExtendedSelection)
        self.use_layer = QPushButton(self.tr("Use as measured layer"), self)
        self.use_pair = QPushButton(self.tr("Use two tiles as A / B"), self)
        self.info = QLabel("", self)
        self.info.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(self.tr("Layer groups"), self))
        layout.addWidget(self.groups, 1)
        layout.addWidget(self.use_layer)
        layout.addWidget(QLabel(self.tr("Tile captures"), self))
        layout.addWidget(self.tiles, 1)
        layout.addWidget(self.use_pair)
        layout.addWidget(self.info)
        self.use_layer.clicked.connect(self.load_selected_layer)
        self.use_pair.clicked.connect(self.load_selected_pair)

    def open_experiment(self, path: str | Path) -> None:
        """List the groups and DHM tile captures of an experiment file."""
        from ..experiment import open_experiment

        self.path = Path(path)
        self.groups.clear()
        self.tiles.clear()
        for row in list_layer_groups(self.path):
            item = QListWidgetItem(f"{row['group_id']}  {row['structure']}  layer {row['layer_id']}"
                                   + ("" if row["has_product"] else "  (no product)"))
            item.setData(ROLE, row["group_id"])
            self.groups.addItem(item)
        with open_experiment(self.path) as f:
            index = f.get("capture_index")
            ids = sorted(index.attrs) if index is not None else []
            for capture_id in ids:
                group = f[index.attrs[capture_id]]
                if "products" in group and len(group["products"]):
                    item = QListWidgetItem(f"{capture_id}  {group.attrs.get('structure', '')}")
                    item.setData(ROLE, capture_id)
                    self.tiles.addItem(item)
        self.info.setText(self.tr("{g} group(s), {t} tile(s)").format(g=self.groups.count(),
                                                                       t=self.tiles.count()))
        self.window.add_recent(self.path)

    def load_selected_layer(self) -> None:
        """Give the selected group's ``LayerProduct`` and its ParameterSet to the Deviation Viewer."""
        item = self.groups.currentItem()
        if item is None:
            return
        group_id = item.data(ROLE)
        self.window.deviation.set_data(product=load_layer(self.path, group_id),
                                       context=layer_context(self.path, group_id))
        self.window.tabs.setCurrentWidget(self.window.deviation)

    def load_selected_pair(self) -> None:
        """Give two selected tiles to the Registration Inspector (first = A)."""
        from ..experiment import read_tile

        items = self.tiles.selectedItems()
        if len(items) != 2:
            self.info.setText(self.tr("Select exactly two tiles."))
            return
        a, b = (read_tile(self.path, it.data(ROLE)) for it in items)
        self.window.registration.set_pair(a, b)
        self.window.tabs.setCurrentWidget(self.window.registration)


class MiraWindow(AppWindow):
    """The MIRA main window."""

    def __init__(self, **kwargs: Any):
        super().__init__(APP_NAME, "MIRA", logger="mira", **kwargs)
        self.tabs = QTabWidget(self)
        self.deviation = DeviationViewer(run_job=self.run_job, operator=lambda: self.operator)
        self.registration = RegistrationInspector(run_job=self.run_job,
                                                  operator=lambda: self.operator)
        self.tabs.addTab(self.deviation, self.tr("Deviation"))
        self.surface = SurfacePanel(run_job=self.run_job, operator=lambda: self.operator)
        self.tabs.addTab(self.registration, self.tr("Registration"))
        self.tabs.addTab(self.surface, self.tr("Surface"))
        self.set_central(self.tabs)
        self.browser = BrowserPanel(self)
        self.add_dock(self.browser, self.tr("Experiment"), "experiment", Qt.LeftDockWidgetArea)
        for panel in (self.deviation, self.registration, self.surface):
            panel.exported.connect(lambda p: self.show_status(self.tr("Exported to ") + p))
        self.recent_requested.connect(self.browser.open_experiment)
        first = self.file_menu.actions()[0]
        for text, slot, key in ((self.tr("&Open experiment file…"), self.ask_experiment,
                                 QKeySequence.Open),
                                (self.tr("Open &target (.npz)…"), self.ask_target, None),
                                (self.tr("Open &height map (.npz)…"), self.ask_height_map, None)):
            action = QAction(text, self)
            if key:
                action.setShortcut(key)
            action.triggered.connect(slot)
            self.file_menu.insertAction(first, action)

    def ask_experiment(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Open experiment file"), "",
                                              "Experiment files (*.h5)")
        if path:
            self._guard(self.browser.open_experiment, path)

    def ask_target(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Open target"), "",
                                              "Targets (*.npz)")
        if path:
            self._guard(lambda p: self.deviation.set_data(target=load_target(p)), path)

    def ask_height_map(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Open height map"), "",
                                              "Height maps (*.npz)")
        if path:
            self._guard(self.open_height_map, path)

    def open_height_map(self, path: str | Path) -> None:
        """Load a height map into the surface panel and show it."""
        height, pixel, source = load_height_map(path)
        self.surface.set_height(height, pixel, source=source)
        self.tabs.setCurrentWidget(self.surface)

    def _guard(self, fn, *args):
        try:
            return fn(*args)
        except Exception as exc:  # noqa: BLE001 - shown to the user, traceback in the log
            logging.getLogger("mira.gui").exception("action failed")
            QMessageBox.warning(self, "MIRA", str(exc))
            return None


def main(argv: list[str] | None = None) -> int:
    """Entry point ``mira-gui``."""
    argv = list(sys.argv if argv is None else argv)
    app = QApplication.instance() or QApplication(argv)
    logging.basicConfig(level=logging.INFO)
    window = MiraWindow()
    window.show()
    return app.exec()
