"""Surface panel (MI-94): areal surface metrology of a height map with ``mira.surface``.

- Height map with the evaluation region (whole map or a centred disc) and the filled holes as
  overlays; the roughness (SL surface) next to it, linked zoom / pan.
- Settings form from ``mira.settings.SurfaceSettings`` (hole filling, form removal, S and L
  filter, region); "Analyse" runs ``mira.surface.analyse`` in a job.
- Parameter table (Sa, Sq, Sp, Sv, Sz, Ssk, Sku) for primary, waviness and roughness, and the
  radial PSD (log-log) with two movable limits at ``1/λc`` and ``1/λs`` that cannot cross
  (``nfqt.plots.BoundedLines``); moving a limit writes the cut-off back into the form.
- Export of the surfaces and parameters through ``nfqt.export.export_bundle``.

Template: ConfocalStudio ``gui`` / ``spectrum_window`` (colleague, used with permission), adapted:
the ISO 16610-61 Gaussian filter replaces its hard FFT band split; computation stays in
``mira.surface``.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from nfqt.export import export_bundle
from nfqt.forms import ParamForm
from nfqt.image import ImageView, OverlayItem
from nfqt.plots import BoundedLines

from ...settings import SurfaceSettings

__all__ = ["SurfacePanel", "PARAMETERS"]

PARAMETERS = ("Sa", "Sq", "Sp", "Sv", "Sz", "Ssk", "Sku")
_BANDS = ("primary", "waviness", "roughness")


def _run_now(area, operation, *, on_success=None, description=""):
    result = operation(None, lambda *_a: None)
    if on_success is not None:
        on_success(result)
    return result


class SurfacePanel(QWidget):
    """Height map, roughness, parameters and PSD of one surface.

    Signals
    -------
    result_ready(object)
        The new ``SurfaceResult``.
    exported(str)
    """

    result_ready = Signal(object)
    exported = Signal(str)

    def __init__(self, *, run_job: Callable | None = None, operator: Callable[[], str] = lambda: "",
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.run_job = run_job or _run_now
        self.operator = operator
        self.height_um: np.ndarray | None = None
        self.pixel_um: tuple[float, float] | None = None
        self.origin_um: tuple[float, float] = (0.0, 0.0)
        self.source = ""
        self.result: Any = None

        self.height_view = ImageView(self, title=self.tr("Height (form removed)"))
        self.roughness_view = ImageView(self, title=self.tr("Roughness (SL surface)"))
        self.roughness_view.link(self.height_view)
        views = QHBoxLayout()
        views.addWidget(self.height_view)
        views.addWidget(self.roughness_view)

        self.form = ParamForm(SurfaceSettings, parent=self)
        self.analyse_button = QPushButton(self.tr("Analyse"), self)
        self.export_button = QPushButton(self.tr("Export…"), self)
        self.info = QLabel(self.tr("Open a height map first."), self)
        self.info.setWordWrap(True)
        side = QVBoxLayout()
        for widget in (self.form, self.analyse_button, self.export_button, self.info):
            side.addWidget(widget)
        side.addStretch(1)

        self.table = QTableWidget(len(_BANDS), len(PARAMETERS) + 1, self)
        self.table.setHorizontalHeaderLabels([self.tr("band"), *PARAMETERS])
        self.psd_plot = pg.PlotWidget(self)
        self.psd_plot.setLogMode(x=True, y=True)
        self.psd_plot.setLabel("bottom", "spatial frequency [1/µm]")
        self.psd_plot.setLabel("left", "PSD [µm⁴]")
        self.limits: BoundedLines | None = None
        bottom = QHBoxLayout()
        bottom.addWidget(self.table, 1)
        bottom.addWidget(self.psd_plot, 1)

        main = QVBoxLayout()
        main.addLayout(views, 3)
        main.addLayout(bottom, 2)
        layout = QHBoxLayout(self)
        layout.addLayout(main, 4)
        layout.addLayout(side, 1)

        self.analyse_button.clicked.connect(self.analyse)
        self.export_button.clicked.connect(self._ask_export)

    # -- data --------------------------------------------------------------------------------
    def set_height(self, height_um, pixel_um, *, origin_um=None, source: str = "") -> None:
        """Use a height map in µm with its pixel size ``(y, x)`` (NaN = invalid)."""
        self.height_um = np.asarray(height_um, float)
        self.pixel_um = tuple(float(v) for v in pixel_um)
        self.origin_um = tuple(float(v) for v in origin_um) if origin_um is not None else (0.0, 0.0)
        self.source = source
        self.result = None
        self.height_view.set_image(self.height_um, pixel_um=self.pixel_um, origin_um=self.origin_um,
                                   unit="µm", cmap="viridis")
        self.info.setText(self.tr("{ny} × {nx} px, pixel {py:g} × {px:g} µm, {inv} invalid").format(
            ny=self.height_um.shape[0], nx=self.height_um.shape[1], py=self.pixel_um[0],
            px=self.pixel_um[1], inv=int((~np.isfinite(self.height_um)).sum())))

    def settings(self) -> SurfaceSettings:
        """The validated settings of the form."""
        return self.form.candidate().validate()

    def analyse(self) -> None:
        """Run ``mira.surface.analyse`` in a job and show the result."""
        if self.height_um is None:
            self.info.setText(self.tr("Open a height map first."))
            return
        from ...surface import analyse

        try:
            kwargs = self.settings().to_mapping()
        except Exception as exc:  # noqa: BLE001 - shown
            self.info.setText(str(exc))
            return
        height, pixel = self.height_um, self.pixel_um
        self.run_job("surface", lambda cancel, progress: analyse(height, pixel, **kwargs),
                     on_success=self.show_result, description=self.tr("Surface analysis…"))

    def show_result(self, result: Any) -> None:
        """Show a ``SurfaceResult``."""
        self.result = result
        filled = np.where(result.valid, result.filled, np.nan)
        self.height_view.set_image(filled, pixel_um=self.pixel_um, origin_um=self.origin_um,
                                   unit="µm", cmap="viridis")
        self.height_view.set_overlay([OverlayItem("mask", ~result.valid, color=(128, 128, 128))])
        roughness = np.where(result.valid, result.bands.roughness, np.nan)
        self.roughness_view.set_image(roughness, pixel_um=self.pixel_um, origin_um=self.origin_um,
                                      unit="µm", cmap="RdBu", symmetric=True)
        for r, band in enumerate(_BANDS):
            self.table.setItem(r, 0, QTableWidgetItem(band))
            values = result.parameters[band]
            for c, key in enumerate(PARAMETERS, start=1):
                self.table.setItem(r, c, QTableWidgetItem(f"{values[key]:.4g}"))
        self._show_psd(result)
        form = result.form
        self.info.setText(self.tr("form {f} (residual RMS {r}) · {n} px evaluated").format(
            f=result.settings.get("form") or self.tr("kept"),
            r=f"{form.rms_residual_um:.4g} µm" if form is not None else "–",
            n=result.parameters["primary"]["n_pixels"]))
        self.result_ready.emit(result)

    def _show_psd(self, result: Any) -> None:
        self.psd_plot.clear()
        self.limits = None
        ok = np.isfinite(result.psd_um4) & (result.psd_freq_per_um > 0) & (result.psd_um4 > 0)
        freq, psd = result.psd_freq_per_um[ok], result.psd_um4[ok]
        if freq.size < 2:
            return
        self.psd_plot.plot(freq, psd, pen=pg.mkPen(60, 120, 220, width=2))
        settings = self.form.value()
        f_low, f_high = float(freq.min()), float(freq.max())
        f_l = 1.0 / settings.l_um if settings.l_um else math.sqrt(f_low * f_high) / 2
        f_s = 1.0 / settings.s_um if settings.s_um else math.sqrt(f_low * f_high) * 2
        if f_s <= f_l:
            f_s = f_l * 2
        # The plot is in log10 units; the lines sit at log10(frequency) and cannot cross.
        self.limits = BoundedLines(self.psd_plot.getPlotItem(), [math.log10(f_l), math.log10(f_s)],
                                   gap=0.01, labels=["1/λc", "1/λs"], parent=self)
        self.limits.changed.connect(self._limits_moved)

    def _limits_moved(self, positions) -> None:
        f_l, f_s = (10.0 ** p for p in positions)
        current = self.form.value()
        self.form.set_value(dataclasses.replace(current, l_um=1.0 / f_l, s_um=1.0 / f_s))

    # -- export ------------------------------------------------------------------------------
    def export(self, folder: str | Path) -> Path:
        """Export height (prepared), waviness, roughness, region and PSD with the parameters."""
        if self.result is None:
            raise ValueError("no analysis yet")
        from ... import __version__

        r = self.result
        path = export_bundle(folder, "SURFACE", {
            "height_um": r.filled, "waviness_um": r.bands.waviness, "roughness_um": r.bands.roughness,
            "region": r.valid, "psd_freq_per_um": r.psd_freq_per_um, "psd_um4": r.psd_um4}, {
            "method": ("mira.surface.analyse: Laplace hole filling, least-squares form removal, "
                       "ISO 16610-61 Gaussian S / L filter (normalised convolution at borders), "
                       "ISO 25178-2 parameters, Parseval-normalised radial PSD"),
            "limitations": ("Filled pixels are excluded from the parameters; values within λc / 2 of "
                            "a border or a large hole are less reliable; parameters refer to the mean "
                            "plane of the evaluated region."),
            "settings": r.settings, "parameters": r.parameters,
            "form": dataclasses.asdict(r.form) | {"form": None} if r.form is not None else None,
            "source": self.source, "operator": self.operator(), "versions": {"mira": __version__}})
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
