"""Deviation Viewer (MI-93): target, measurement and deviation side by side.

- Target (``LayerTarget``), measured layer (``LayerProduct``) and deviation (``DeviationReport``)
  with linked zoom / pan in stage µm (each on its own grid and origin).
- Deviation with a symmetric diverging map and the ±k·σ classes as an overlay (too low blue, too
  high red); invalid pixels grey.
- Statistics table (whole layer and per segment), coverage / validity line, histogram.
- Layout (MI-107): the views wrap to two rows or one column when the widget is narrow; the
  settings column has a bounded width and scrolls, so it never squeezes the views.
- Settings form from ``mira.settings.EvaluationSettings`` (MI-98); "Compare" runs
  ``evaluate_layer`` in a job; export through ``nfqt.export.export_bundle``.

Δn for the height domain comes from the material snapshot of the experiment / target and can be
replaced here when the wrong material was entered (decision M-G5); the replacement is stored with
the result. Templates: Albameasure ``phase_comparison`` difference, ConfocalStudio export
(colleague, used with permission).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QFormLayout, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QPushButton, QScrollArea, QSplitter,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from nfqt.export import export_bundle
from nfqt.forms import ParamForm
from nfqt.image import ImageView, OverlayItem

from ...settings import EvaluationSettings
from ..data import class_map, deviation_histogram, stats_rows

__all__ = ["DeviationViewer"]

_COLUMNS = ("rmse", "mae", "sigma", "mean", "n_valid")


def _run_now(area, operation, *, on_success=None, description=""):
    result = operation(None, lambda *_a: None)
    if on_success is not None:
        on_success(result)
    return result


class DeviationViewer(QWidget):
    """Target / measured / deviation views with classes, statistics and histogram.

    Signals
    -------
    report_ready(object)
        The new ``DeviationReport``.
    exported(str)
    """

    report_ready = Signal(object)
    exported = Signal(str)

    #: Narrowest width of one image view in px; below it the views wrap to fewer columns
    #: (title and colour bar stay visible, MI-107).
    VIEW_MIN_WIDTH_PX = 360
    #: Width range of the settings column (it scrolls instead of taking the views' width).
    SIDE_MIN_WIDTH_PX = 220
    SIDE_MAX_WIDTH_PX = 380

    def __init__(self, *, run_job: Callable | None = None, operator: Callable[[], str] = lambda: "",
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.run_job = run_job or _run_now
        self.operator = operator
        self.product: Any = None
        self.target: Any = None
        self.report: Any = None
        self.context: dict = {}

        self.views_area = QWidget(self)
        self.views_grid = QGridLayout(self.views_area)
        self.views_grid.setContentsMargins(0, 0, 0, 0)
        self.target_view = ImageView(self.views_area, title=self.tr("Target"))
        self.measured_view = ImageView(self.views_area, title=self.tr("Measured"))
        self.deviation_view = ImageView(self.views_area, title=self.tr("Deviation (measured − expected)"))
        self.measured_view.link(self.target_view)
        self.deviation_view.link(self.target_view)
        self.view_columns = 0
        self._arrange_views(3)
        self.views_area.installEventFilter(self)

        self.form = ParamForm(EvaluationSettings, parent=self)
        self.delta_n_box = QDoubleSpinBox(self)
        self.delta_n_box.setDecimals(4)
        self.delta_n_box.setRange(0.0, 3.0)
        self.delta_n_box.setSpecialValueText(self.tr("from material snapshot"))
        self.delta_n_box.setToolTip(self.tr("Replace n_structure when the wrong material was "
                                            "entered; stored with the result."))
        self.classes_box = QCheckBox(self.tr("Show ±k·σ classes"), self)
        self.classes_box.setChecked(True)
        self.compare_button = QPushButton(self.tr("Compare"), self)
        self.export_button = QPushButton(self.tr("Export…"), self)
        self.validity_label = QLabel("", self)
        self.validity_label.setWordWrap(True)
        side_panel = QWidget(self)
        side = QVBoxLayout(side_panel)
        side.addWidget(self.form)
        override = QFormLayout()
        override.addRow(self.tr("n_structure override"), self.delta_n_box)
        side.addLayout(override)
        side.addWidget(self.classes_box)
        side.addWidget(self.compare_button)
        side.addWidget(self.export_button)
        side.addWidget(self.validity_label)
        side.addStretch(1)
        # MI-107: the settings never take the width of the views; they scroll instead
        self.side_scroll = QScrollArea(self)
        self.side_scroll.setWidgetResizable(True)
        self.side_scroll.setFrameShape(QFrame.NoFrame)
        self.side_scroll.setWidget(side_panel)
        self.side_scroll.setMinimumWidth(self.SIDE_MIN_WIDTH_PX)
        self.side_scroll.setMaximumWidth(self.SIDE_MAX_WIDTH_PX)

        self.table = QTableWidget(0, len(_COLUMNS) + 1, self)
        self.table.setHorizontalHeaderLabels([self.tr("region"), *_COLUMNS])
        self.histogram = pg.PlotWidget(self)
        self.histogram.setLabel("bottom", "deviation")
        bottom = QHBoxLayout()
        bottom.addWidget(self.table, 1)
        bottom.addWidget(self.histogram, 1)

        main_panel = QWidget(self)
        main = QVBoxLayout(main_panel)
        main.setContentsMargins(0, 0, 0, 0)
        main.addWidget(self.views_area, 3)
        main.addLayout(bottom, 2)
        self.splitter = QSplitter(Qt.Horizontal, self)
        self.splitter.addWidget(main_panel)
        self.splitter.addWidget(self.side_scroll)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self.splitter.setCollapsible(0, False)
        self._side_moved = False
        self.splitter.splitterMoved.connect(lambda *_: setattr(self, "_side_moved", True))
        layout = QHBoxLayout(self)
        layout.addWidget(self.splitter)

        self.compare_button.clicked.connect(self.compare)
        self.classes_box.toggled.connect(lambda *_: self._show_classes())
        self.export_button.clicked.connect(self._ask_export)

    # -- layout (MI-107) ---------------------------------------------------------------------
    def _arrange_views(self, columns: int) -> None:
        """Place target, measured and deviation in ``columns`` columns (3, 2 or 1)."""
        columns = max(1, min(3, int(columns)))
        if columns == self.view_columns:
            return
        views = (self.target_view, self.measured_view, self.deviation_view)
        for view in views:
            self.views_grid.removeWidget(view)
        for index, view in enumerate(views):
            self.views_grid.addWidget(view, index // columns, index % columns)
        for c in range(3):
            self.views_grid.setColumnStretch(c, 1 if c < columns else 0)
        self.view_columns = columns

    def _fit_side(self) -> None:
        """Give the settings column the room the views can spare (until the user drags it)."""
        if self._side_moved:
            return
        total = self.splitter.width() - self.splitter.handleWidth()
        side = total - 2 * self.VIEW_MIN_WIDTH_PX - self.views_grid.horizontalSpacing()
        if side < self.SIDE_MIN_WIDTH_PX:  # not even two columns: keep one readable column
            side = total - self.VIEW_MIN_WIDTH_PX
        side = max(self.SIDE_MIN_WIDTH_PX, min(self.SIDE_MAX_WIDTH_PX, side))
        self.splitter.setSizes([max(total - side, 0), side])

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        """Fit the settings column to the new width (MI-107)."""
        super().resizeEvent(event)
        self._fit_side()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        """Re-arrange the views when their area changes its width."""
        if watched is self.views_area and event.type() == QEvent.Resize:
            spacing = self.views_grid.horizontalSpacing()
            width = event.size().width()
            self._arrange_views((width + spacing) // (self.VIEW_MIN_WIDTH_PX + spacing))
        return super().eventFilter(watched, event)

    # -- data --------------------------------------------------------------------------------
    def set_data(self, product: Any = None, target: Any = None, *, context: dict | None = None):
        """Use a ``LayerProduct`` and / or a ``LayerTarget`` (``context`` as for evaluate_layer)."""
        if product is not None:
            self.product = product
            g = product.grid
            self.measured_view.set_image(np.asarray(product.phase_rad), pixel_um=g.pixel_um,
                                         origin_um=g.origin_um, unit="rad", cmap="twilight")
        if target is not None:
            self.target = target
            g = target.grid
            unit = "µm" if target.domain == "height" else "rad"
            self.target_view.set_image(np.asarray(target.values), pixel_um=g.pixel_um,
                                       origin_um=g.origin_um, unit=unit, cmap="viridis")
        if context is not None:
            self.context = dict(context)

    def settings(self) -> EvaluationSettings:
        """The validated settings of the form."""
        return self.form.candidate().validate()

    def compare(self) -> None:
        """Run ``evaluate_layer`` in a job and show the report."""
        if self.product is None or self.target is None:
            self.validity_label.setText(self.tr("Open a layer product and a target first."))
            return
        from ...api import evaluate_layer

        product, target = self.product, self.target
        context = dict(self.context)
        if self.delta_n_box.value() > 0:
            context["n_structure"] = self.delta_n_box.value()
            context["n_structure_source"] = "override in the MIRA GUI"
        settings = self.settings().to_mapping()

        def operation(cancel, progress):
            if self.delta_n_box.value() > 0 and getattr(target, "n_structure", None) is not None:
                import dataclasses

                return evaluate_layer(product, dataclasses.replace(
                    target, n_structure=self.delta_n_box.value()), context=context,
                    settings=settings)
            return evaluate_layer(product, target, context=context, settings=settings)

        self.run_job("deviation", operation, on_success=self.show_report,
                     description=self.tr("Comparing with the target…"))

    def show_report(self, report: Any) -> None:
        """Show a ``DeviationReport``."""
        self.report = report
        g = report.grid
        unit = "µm" if report.domain == "height" else "rad"
        deviation = np.where(np.asarray(report.valid, bool), np.asarray(report.deviation), np.nan)
        self.deviation_view.set_image(deviation, pixel_um=g.pixel_um, origin_um=g.origin_um,
                                      unit=unit, cmap="RdBu", symmetric=True)
        self._show_classes()
        rows = stats_rows(report)
        self.table.setRowCount(len(rows))
        for r, (name, values) in enumerate(rows):
            self.table.setItem(r, 0, QTableWidgetItem(name))
            for c, key in enumerate(_COLUMNS, start=1):
                value = values.get(key)
                text = "–" if value is None else (f"{value:d}" if isinstance(value, int)
                                                  else f"{value:.4g}")
                self.table.setItem(r, c, QTableWidgetItem(text))
        edges, counts = deviation_histogram(report)
        self.histogram.clear()
        self.histogram.plot(edges, counts, stepMode="center", fillLevel=0,
                            brush=pg.mkBrush(100, 150, 255, 120))
        self.histogram.setLabel("bottom", f"deviation [{unit}]")
        validity = dict(report.stats.get("validity") or {})
        classification = dict(report.stats.get("classification") or {})
        self.validity_label.setText(self.tr(
            "coverage {cov:.1%} ({ok}) · too low {lo:.1%} · too high {hi:.1%} · "
            "{n} warning(s)").format(
            cov=validity.get("target_coverage") or 0.0,
            ok=self.tr("ok") if validity.get("coverage_ok") else self.tr("too low"),
            lo=classification.get("too_low_fraction") or 0.0,
            hi=classification.get("too_high_fraction") or 0.0, n=len(report.warnings)))
        self.report_ready.emit(report)

    def _show_classes(self) -> None:
        if self.report is None:
            return
        if not self.classes_box.isChecked():
            self.deviation_view.set_overlay([])
            return
        classes = class_map(self.report)
        self.deviation_view.set_overlay([OverlayItem("mask", classes == -1, color="b"),
                                         OverlayItem("mask", classes == 1, color="r"),
                                         OverlayItem("mask", np.isnan(classes), color=(128, 128, 128))])

    # -- export ------------------------------------------------------------------------------
    def export(self, folder: str | Path) -> Path:
        """Export the report (deviation, valid, classes) with its statistics."""
        if self.report is None:
            raise ValueError("no comparison yet")
        from ... import __version__

        r = self.report
        header, _ = r.to_message()
        path = export_bundle(folder, "DEVIATION", {
            "deviation": np.asarray(r.deviation), "valid": np.asarray(r.valid),
            "classes": class_map(r)}, {
            "method": ("mira.api.evaluate_layer: levelling on the substrate, comparison in the "
                       f"{r.domain} domain, classes ±k·σ"),
            "limitations": ("Valid only inside the target coverage; σ and k as in the report; "
                            "height results depend on the refractive indices used."),
            "report": header, "operator": self.operator(),
            "n_structure_override": self.delta_n_box.value() or None,
            "versions": {"mira": __version__}})
        self.exported.emit(str(path))
        return path

    def _ask_export(self) -> None:
        from PySide6.QtWidgets import QFileDialog, QMessageBox

        folder = QFileDialog.getExistingDirectory(self, self.tr("Export into"))
        if folder:
            try:
                self.export(folder)
            except ValueError as exc:
                QMessageBox.information(self, self.tr("Export"), str(exc))
