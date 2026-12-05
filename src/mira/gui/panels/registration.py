"""Registration Inspector (MI-92) with the manual mode (MI-99).

- A (reference) and B (moving) tile products side by side, and an overlay view: magenta / green
  blend with a slider (white = both bright) or the difference.
- "Register" runs ``register_pair`` with ``RegistrationSettings`` (MI-98) and shows shift,
  confidence, isotropy and flag.
- Control points: in point mode a click on A, then on B adds a pair; ``fit_control_points`` gives
  the rigid transform, residual vectors (drawn on B), RMS and outliers; undo / clear.
- Manual mode (decision M-G3): when the automatic registration fails, the user tries filters and
  methods (signal, whitening, low-pass, iterations … from the settings form) and saves a working
  setting as a named profile; if no filter works, points clicked on A form a polygon around the
  structure (manual identification, its mask). Every manual result is marked ``manual`` and kept
  next to the automatic one, never replacing it silently.
- Export of the transform with ``method`` / ``limitations``.

Template: Albameasure ``phase_comparison_panel`` (colleague, used with permission); all
computation in ``mira.register``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QButtonGroup, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QRadioButton, QSlider, QVBoxLayout, QWidget)
from PySide6.QtCore import Qt

from nfqt.export import export_bundle
from nfqt.forms import ParamForm
from nfqt.image import ImageView, OverlayItem

from ...settings import RegistrationSettings
from ..data import RegistrationProfile, blend, difference, polygon_mask, save_profile

__all__ = ["RegistrationInspector"]

MODES = ("view", "points", "polygon")


def _run_now(area, operation, *, on_success=None, description=""):
    result = operation(None, lambda *_a: None)
    if on_success is not None:
        on_success(result)
    return result


def _image(product) -> np.ndarray:
    return np.angle(np.asarray(product.field))


class RegistrationInspector(QWidget):
    """A / B / overlay views, automatic and manual registration, control points, polygon.

    Signals
    -------
    registered(object)
        A ``TileRegistration`` (automatic or manual).
    exported(str)
    """

    registered = Signal(object)
    exported = Signal(str)

    def __init__(self, *, run_job: Callable | None = None, operator: Callable[[], str] = lambda: "",
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.run_job = run_job or _run_now
        self.operator = operator
        self.a: Any = None
        self.b: Any = None
        self.automatic: Any = None
        self.manual: Any = None
        self.manual_kind = ""
        self.fit: Any = None
        self.points_a: list[tuple[float, float]] = []  # (y, x) µm
        self.points_b: list[tuple[float, float]] = []
        self.polygon: list[tuple[float, float]] = []  # (y, x) µm on A
        self.mask: np.ndarray | None = None
        self.profile: RegistrationProfile | None = None
        self._pending_a: tuple[float, float] | None = None

        self.view_a = ImageView(self, title=self.tr("A (reference)"))
        self.view_b = ImageView(self, title=self.tr("B (moving)"))
        self.view_overlay = ImageView(self, title=self.tr("Overlay"))
        self.view_b.link(self.view_a)
        self.view_overlay.link(self.view_a)
        views = QHBoxLayout()
        for view in (self.view_a, self.view_b, self.view_overlay):
            views.addWidget(view)

        self.alpha = QSlider(Qt.Horizontal, self)
        self.alpha.setRange(0, 100)
        self.alpha.setValue(50)
        self.diff_box = QRadioButton(self.tr("Difference"), self)
        self.blend_box = QRadioButton(self.tr("Blend"), self)
        self.blend_box.setChecked(True)
        overlay_row = QHBoxLayout()
        overlay_row.addWidget(self.blend_box)
        overlay_row.addWidget(self.diff_box)
        overlay_row.addWidget(QLabel(self.tr("A ← → B"), self))
        overlay_row.addWidget(self.alpha, 1)

        self.mode_group = QButtonGroup(self)
        mode_row = QHBoxLayout()
        self.mode_buttons = {}
        for i, (mode, text) in enumerate((("view", self.tr("View")),
                                          ("points", self.tr("Control points")),
                                          ("polygon", self.tr("Polygon on A")))):
            button = QRadioButton(text, self)
            self.mode_group.addButton(button, i)
            self.mode_buttons[mode] = button
            mode_row.addWidget(button)
        self.mode_buttons["view"].setChecked(True)

        self.form = ParamForm(RegistrationSettings, show_advanced=True, parent=self)
        self.register_button = QPushButton(self.tr("Register (automatic)"), self)
        self.try_button = QPushButton(self.tr("Try these settings (manual)"), self)
        self.fit_button = QPushButton(self.tr("Fit control points"), self)
        self.undo_button = QPushButton(self.tr("Undo pair"), self)
        self.clear_button = QPushButton(self.tr("Clear"), self)
        self.polygon_button = QPushButton(self.tr("Close polygon → mask"), self)
        self.profile_name = QLineEdit(self)
        self.profile_name.setPlaceholderText(self.tr("profile name"))
        self.save_profile_button = QPushButton(self.tr("Save profile…"), self)
        self.export_button = QPushButton(self.tr("Export transform…"), self)
        self.result_label = QLabel("", self)
        self.result_label.setWordWrap(True)
        side = QVBoxLayout()
        side.addWidget(self.form)
        for w in (self.register_button, self.try_button, self.fit_button, self.undo_button,
                  self.clear_button, self.polygon_button, self.profile_name,
                  self.save_profile_button, self.export_button, self.result_label):
            side.addWidget(w)
        side.addStretch(1)

        main = QVBoxLayout()
        main.addLayout(views, 1)
        main.addLayout(overlay_row)
        main.addLayout(mode_row)
        layout = QHBoxLayout(self)
        layout.addLayout(main, 4)
        layout.addLayout(side, 1)

        self.alpha.valueChanged.connect(lambda *_: self.update_overlay())
        self.diff_box.toggled.connect(lambda *_: self.update_overlay())
        self.register_button.clicked.connect(self.register_automatic)
        self.try_button.clicked.connect(self.register_manual)
        self.fit_button.clicked.connect(self.fit_points)
        self.undo_button.clicked.connect(self.undo_pair)
        self.clear_button.clicked.connect(self.clear_points)
        self.polygon_button.clicked.connect(self.close_polygon)
        self.export_button.clicked.connect(self._ask_export)
        self.view_a.plot.scene().sigMouseClicked.connect(lambda e: self._on_click(e, "a"))
        self.view_b.plot.scene().sigMouseClicked.connect(lambda e: self._on_click(e, "b"))

    # -- data --------------------------------------------------------------------------------
    def set_pair(self, a: Any, b: Any) -> None:
        """Two ``TileProduct`` objects (same pixel size)."""
        self.a, self.b = a, b
        for view, product, name in ((self.view_a, a, "A"), (self.view_b, b, "B")):
            g = product.grid
            view.set_image(_image(product), pixel_um=g.pixel_um, origin_um=g.origin_um,
                           unit="rad", cmap="twilight")
        self.automatic = self.manual = self.fit = None
        self.clear_points()
        self.update_overlay()

    def update_overlay(self) -> None:
        """Blend or difference of A and B (shown on A's grid; sizes must match)."""
        if self.a is None or self.b is None:
            return
        ia, ib = _image(self.a), _image(self.b)
        if ia.shape != ib.shape:
            self.result_label.setText(self.tr("A and B differ in size: no overlay."))
            return
        g = self.a.grid
        if self.diff_box.isChecked():
            self.view_overlay.set_image(difference(ia, ib), pixel_um=g.pixel_um,
                                        origin_um=g.origin_um, cmap="RdBu", symmetric=True)
        else:
            self.view_overlay.set_image(blend(ia, ib, self.alpha.value() / 100.0),
                                        pixel_um=g.pixel_um, origin_um=g.origin_um)

    def mode(self) -> str:
        """Current click mode."""
        return MODES[self.mode_group.checkedId()]

    # -- registration ------------------------------------------------------------------------
    def _register(self, settings: RegistrationSettings):
        from ...register import register_pair

        missing = settings.missing()
        if missing:
            raise ValueError(f"set {', '.join(missing)} first (no defaults until M7)")
        a, b = self.a, self.b
        return register_pair(np.asarray(b.field), b.grid, np.asarray(a.field), a.grid,
                             **settings.validate().to_mapping())

    def register_automatic(self) -> None:
        """``register_pair`` with the form settings, stored as the automatic result."""
        self._run(lambda: self._register(self.form.candidate()), manual=False)

    def register_manual(self) -> None:
        """Same call, but the result is a manual try (kept next to the automatic one)."""
        self._run(lambda: self._register(self.form.candidate()), manual=True)

    def _run(self, fn, *, manual: bool) -> None:
        if self.a is None or self.b is None:
            self.result_label.setText(self.tr("Open two tiles first."))
            return
        try:
            self.form.candidate().validate()
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.result_label.setText(str(exc))
            return
        missing = self.form.candidate().missing()
        if missing:
            self.result_label.setText(self.tr("Set {names} first (no defaults until M7).").format(
                names=", ".join(missing)))
            return

        def done(result):
            if manual:
                self.manual, self.manual_kind = result, "settings"
            else:
                self.automatic = result
            self._show_result()
            self.registered.emit(result)

        self.run_job("registration", lambda cancel, progress: fn(), on_success=done,
                     description=self.tr("Registering…"))

    def _show_result(self) -> None:
        lines = []
        for label, r in ((self.tr("automatic"), self.automatic), (self.tr("manual"), self.manual)):
            if r is None:
                continue
            lines.append(self.tr("{label}: shift ({y:.3f}, {x:.3f}) µm, confidence {c:.2f}, "
                                 "isotropy {i}, {flag}").format(
                label=label, y=r.shift_um[0], x=r.shift_um[1], c=r.confidence,
                i="–" if r.isotropy is None else f"{r.isotropy:.2f}",
                flag=self.tr("flagged: ") + str(r.reason) if r.flagged else self.tr("accepted")))
        if self.fit is not None:
            lines.append(self.tr("control points: n = {n}, RMS {rms:.3f} µm, {o} outlier(s), "
                                 "angle {a:.3f}°").format(
                n=self.fit.n_points, rms=self.fit.rms_um, o=int(np.sum(self.fit.outliers)),
                a=np.degrees(self.fit.angle_rad)))
        if self.mask is not None:
            lines.append(self.tr("manual structure mask: {n} px").format(n=int(self.mask.sum())))
        self.result_label.setText("\n".join(lines))

    # -- clicks: control points and polygon --------------------------------------------------
    def _on_click(self, event, which: str) -> None:
        view = self.view_a if which == "a" else self.view_b
        point = view.plot.vb.mapSceneToView(event.scenePos())
        self.add_click(which, point.y(), point.x())

    def add_click(self, which: str, y_um: float, x_um: float) -> None:
        """Handle a click at ``(y, x)`` µm on view A or B according to the mode."""
        mode = self.mode()
        if mode == "points":
            if which == "a":
                self._pending_a = (y_um, x_um)
            elif self._pending_a is not None:
                self.points_a.append(self._pending_a)
                self.points_b.append((y_um, x_um))
                self._pending_a = None
            self._draw_points()
        elif mode == "polygon" and which == "a":
            self.polygon.append((y_um, x_um))
            self._draw_points()

    def _draw_points(self) -> None:
        a_items = [OverlayItem("point", (x, y), color="m") for y, x in self.points_a]
        b_items = [OverlayItem("point", (x, y), color="g") for y, x in self.points_b]
        if self._pending_a is not None:
            a_items.append(OverlayItem("point", (self._pending_a[1], self._pending_a[0]), "y"))
        if self.polygon:
            ys, xs = zip(*(self.polygon + self.polygon[:1]))
            a_items.append(OverlayItem("polyline", (xs, ys), color="c"))
        if self.mask is not None:
            a_items.append(OverlayItem("mask", self.mask, color="c"))
        if self.fit is not None:  # residual vectors (predicted − measured), drawn ×10
            predicted = self.fit.apply(np.asarray(self.points_a))
            for (y, x), (py, px) in zip(self.points_b, predicted):
                dy, dx = py - y, px - x
                b_items.append(OverlayItem("polyline", ([x, x + 10 * dx], [y, y + 10 * dy]),
                                           color="r"))
        self.view_a.set_overlay(a_items)
        self.view_b.set_overlay(b_items)

    def undo_pair(self) -> None:
        """Remove the last control-point pair."""
        if self.points_a:
            self.points_a.pop()
            self.points_b.pop()
        self.fit = None
        self._draw_points()

    def clear_points(self) -> None:
        """Remove pairs, polygon and mask."""
        self.points_a, self.points_b, self.polygon = [], [], []
        self._pending_a, self.fit, self.mask = None, None, None
        self._draw_points()

    def fit_points(self):
        """Fit the control points (``fit_control_points``) and keep a manual registration."""
        from ...register import fit_control_points, registration_from_control_points

        if len(self.points_a) < 2:
            self.result_label.setText(self.tr("Set at least two control-point pairs."))
            return None
        self.fit = fit_control_points(np.asarray(self.points_a), np.asarray(self.points_b))
        self.manual = registration_from_control_points(self.fit)
        self.manual_kind = "control_points"
        self._draw_points()
        self._show_result()
        self.registered.emit(self.manual)
        return self.fit

    def close_polygon(self) -> np.ndarray | None:
        """Turn the polygon on A into the manual structure mask."""
        if self.a is None or len(self.polygon) < 3:
            self.result_label.setText(self.tr("Click at least three points on A in polygon mode."))
            return None
        g = self.a.grid
        points_px = [((y - g.origin_um[0]) / g.pixel_um[0], (x - g.origin_um[1]) / g.pixel_um[1])
                     for y, x in self.polygon]
        self.mask = polygon_mask(points_px, tuple(g.shape))
        self.manual_kind = self.manual_kind or "polygon"
        self._draw_points()
        self._show_result()
        return self.mask

    # -- profiles and export -----------------------------------------------------------------
    def save_profile(self, folder: str | Path, name: str | None = None) -> Path:
        """Save the current settings (and polygon) as a named profile (MI-99)."""
        name = (name or self.profile_name.text()).strip()
        if not name:
            raise ValueError("give the profile a name")
        g = self.a.grid if self.a is not None else None
        polygon_px = ([[(y - g.origin_um[0]) / g.pixel_um[0], (x - g.origin_um[1]) / g.pixel_um[1]]
                       for y, x in self.polygon] if g is not None else [])
        self.profile = RegistrationProfile(name, self.form.candidate().to_mapping(), polygon_px)
        return save_profile(Path(folder) / f"{name}.json", self.profile)

    def apply_profile(self, profile: RegistrationProfile) -> None:
        """Load a profile's settings into the form (and its polygon)."""
        self.form.set_value(RegistrationSettings.from_mapping(profile.settings))
        self.profile = profile
        if profile.polygon_yx_px and self.a is not None:
            g = self.a.grid
            self.polygon = [(g.origin_um[0] + r * g.pixel_um[0], g.origin_um[1] + c * g.pixel_um[1])
                            for r, c in profile.polygon_yx_px]
            self.close_polygon()

    def export(self, folder: str | Path) -> Path:
        """Export automatic and manual results, control points and mask."""
        if self.automatic is None and self.manual is None:
            raise ValueError("no registration yet")
        from ... import __version__

        def as_dict(r):
            return None if r is None else {
                "shift_um": list(r.shift_um), "confidence": r.confidence, "method": r.method,
                "flagged": r.flagged, "reason": r.reason, "isotropy": r.isotropy}

        arrays = {}
        if self.points_a:
            arrays["points_a_um"] = np.asarray(self.points_a)
            arrays["points_b_um"] = np.asarray(self.points_b)
        if self.fit is not None:
            arrays["residuals_um"] = np.asarray(self.fit.residuals_um)
            arrays["residual_vectors_um"] = (self.fit.apply(np.asarray(self.points_a))
                                             - np.asarray(self.points_b))
        if self.mask is not None:
            arrays["manual_mask"] = self.mask
        if not arrays:
            arrays["shift_um"] = np.asarray((self.manual or self.automatic).shift_um)
        path = export_bundle(folder, "REGISTRATION", arrays, {
            "method": ("mira.register.register_pair (phase correlation with sub-pixel refinement)"
                       + ("; manual: " + self.manual_kind if self.manual is not None else "")),
            "limitations": ("Acceptance limits are user settings until M7; a manual result is "
                            "marked 'manual' and does not replace the automatic one."),
            "automatic": as_dict(self.automatic), "manual": as_dict(self.manual),
            "manual_kind": self.manual_kind or None,
            "settings": self.form.candidate().to_mapping(),
            "profile": self.profile.name if self.profile else None,
            "operator": self.operator(), "versions": {"mira": __version__}})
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
