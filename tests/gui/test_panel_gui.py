"""Deviation Viewer, Registration Inspector (+ manual mode) and the main window (offscreen)."""

import json

import numpy as np
import pytest
from PySide6.QtCore import QSettings

from mira.gui.panels.deviation import DeviationViewer
from mira.gui.panels.registration import RegistrationInspector


def _layer():
    from test_deviation import OPTICS, _product, _target, _truth

    return _product(_truth(1.5), noise=0.01), _target(2.0), OPTICS


def test_deviation_viewer_compare_classes_table_export(qtbot, tmp_path):
    viewer = DeviationViewer(operator=lambda: "HR")  # jobs run synchronously
    qtbot.addWidget(viewer)
    viewer.compare()
    assert "Open a layer" in viewer.validity_label.text()
    product, target, optics = _layer()
    viewer.set_data(product, target, context={"phase_sign": optics.phase_sign})
    viewer.form.editors["sigma"].set_box.setChecked(True)
    viewer.form.editors["sigma"].widget.setValue(0.01)
    viewer.compare()
    report = viewer.report
    assert report is not None and viewer.table.rowCount() == 3
    assert len(viewer.deviation_view.overlay_items) == 3
    assert "coverage" in viewer.validity_label.text()
    assert viewer.measured_view.plot.vb.linkedView(0) is viewer.target_view.plot.vb
    viewer.classes_box.setChecked(False)
    assert viewer.deviation_view.overlay_items == []
    meta = json.loads((viewer.export(tmp_path) / "meta.json").read_text(encoding="utf-8"))
    assert meta["operator"] == "HR" and meta["report"]["domain"] == report.domain


def test_deviation_viewer_n_structure_override(qtbot):
    viewer = DeviationViewer()
    qtbot.addWidget(viewer)
    product, target, optics = _layer()
    viewer.set_data(product, target, context={"phase_sign": optics.phase_sign})
    viewer.compare()
    first = viewer.report.stats["rmse"]
    viewer.delta_n_box.setValue(1.6)
    viewer.compare()
    assert viewer.report.stats["rmse"] != pytest.approx(first)


@pytest.mark.parametrize("width, columns", [(1300, 2), (1700, 3), (800, 1)])
def test_deviation_viewer_keeps_views_readable_when_narrow(qtbot, width, columns):
    """MI-107: the settings column never squeezes the views; they wrap instead of being cut."""
    viewer = DeviationViewer()
    qtbot.addWidget(viewer)
    product, target, optics = _layer()
    viewer.set_data(product, target, context={"phase_sign": optics.phase_sign})
    viewer.resize(width, 800)
    viewer.show()
    qtbot.waitExposed(viewer)
    views = (viewer.target_view, viewer.measured_view, viewer.deviation_view)

    def readable():
        # every view at least VIEW_MIN_WIDTH_PX wide, the colour bar fully inside the view
        return viewer.view_columns == columns and all(
            view.width() >= DeviationViewer.VIEW_MIN_WIDTH_PX - 1
            and (not view.histogram.isVisible()
                 or view.histogram.sceneBoundingRect().right() <= view.graphics.width() + 1)
            for view in views)

    qtbot.waitUntil(readable, timeout=3000)
    assert viewer.side_scroll.width() <= DeviationViewer.SIDE_MAX_WIDTH_PX
    assert viewer.target_view.histogram.sceneBoundingRect().width() > 0


def _tiles():
    from mira.products import Grid, TileProduct

    rng = np.random.default_rng(0)
    base = rng.normal(size=(64, 64))
    from scipy.ndimage import gaussian_filter, shift as nd_shift

    smooth = gaussian_filter(base, 2)
    moved = nd_shift(smooth, (0, 3), order=1, mode="wrap")
    def tile(img, x0, pid):
        return TileProduct(field=np.exp(1j * img * 3).astype(np.complex64),
                           grid=Grid((0.0, x0), (0.1, 0.1), (64, 64)), z_um=0.0,
                           propagation_index=1.0, wavelength_um=0.675, product_id=pid,
                           context_id=None, position_actual_um={"x": x0, "y": 0.0, "z": 0.0})
    return tile(smooth, 0.0, "a"), tile(moved, 0.0, "b")


def test_registration_automatic_points_polygon_profile_export(qtbot, tmp_path):
    insp = RegistrationInspector(operator=lambda: "HR")
    qtbot.addWidget(insp)
    a, b = _tiles()
    insp.set_pair(a, b)
    assert insp.view_overlay.data.shape == (64, 64, 3)
    insp.diff_box.setChecked(True)
    assert insp.view_overlay.data.ndim == 2
    insp.register_automatic()
    assert "Set pose_tolerance_um" in insp.result_label.text()
    for name, value in (("pose_tolerance_um", 1.0), ("min_confidence", 0.0),
                        ("min_isotropy", 0.0)):
        insp.form.editors[name].set_box.setChecked(True)
        insp.form.editors[name].widget.setValue(value)
    insp.register_automatic()
    assert insp.automatic is not None and "automatic: shift" in insp.result_label.text()
    insp.form.editors["whitening"].widget.setValue(0.9)
    insp.register_manual()
    assert insp.manual is not None and insp.manual_kind == "settings"
    assert insp.automatic is not None  # manual never replaces the automatic result
    insp.mode_buttons["points"].setChecked(True)
    for (ya, xa), (yb, xb) in (((1, 1), (1, 1.3)), ((5, 1), (5, 1.3)), ((3, 5), (3, 5.3))):
        insp.add_click("a", ya, xa)
        insp.add_click("b", yb, xb)
    fit = insp.fit_points()
    assert fit.n_points == 3 and fit.translation_um[1] == pytest.approx(0.3, abs=1e-6)
    assert insp.manual_kind == "control_points" and "RMS" in insp.result_label.text()
    insp.undo_pair()
    assert len(insp.points_a) == 2 and insp.fit is None
    insp.mode_buttons["polygon"].setChecked(True)
    for y, x in ((1, 1), (1, 5), (5, 5), (5, 1)):
        insp.add_click("a", y, x)
    mask = insp.close_polygon()
    assert mask.sum() > 0 and "manual structure mask" in insp.result_label.text()
    path = insp.save_profile(tmp_path, "strong-whitening")
    profile = json.loads(path.read_text(encoding="utf-8"))
    assert profile["settings"]["whitening"] == 0.9 and len(profile["polygon_yx_px"]) == 4
    meta = json.loads((insp.export(tmp_path / "out") / "meta.json").read_text(encoding="utf-8"))
    assert meta["automatic"] and meta["manual"] and meta["manual_kind"] == "control_points"


def test_registration_apply_profile(qtbot, tmp_path):
    from mira.gui.data import RegistrationProfile

    insp = RegistrationInspector()
    qtbot.addWidget(insp)
    a, b = _tiles()
    insp.set_pair(a, b)
    insp.apply_profile(RegistrationProfile("p", {"whitening": 0.2, "iterations": 3},
                                           [[5, 5], [5, 30], [30, 30]]))
    assert insp.form.candidate().whitening == pytest.approx(0.2)
    assert insp.mask is not None and insp.mask.sum() > 0


def test_main_window(qtbot, tmp_path):
    from mira.gui.app import MiraWindow

    win = MiraWindow(session_path=tmp_path / "s.json",
                     settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    qtbot.addWidget(win)
    assert [win.tabs.tabText(i) for i in range(win.tabs.count())] == ["Deviation", "Registration",
                                                                      "Surface"]
    assert {"experiment", "log"} <= set(win.docks)
    assert win.file_menu.actions()[0].text() == "&Open experiment file…"


def test_a_layer_from_the_browser_brings_its_parameter_set(qtbot, tmp_path):
    """Regression: the viewer got no context, so a height target always failed on phase_sign."""
    from test_data import _example_with_phase_sign

    from mira.gui.app import MiraWindow

    win = MiraWindow(session_path=tmp_path / "s.json",
                     settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    qtbot.addWidget(win)
    win.browser.open_experiment(_example_with_phase_sign(tmp_path, phase_sign=1))
    win.browser.groups.setCurrentRow(0)
    win.browser.load_selected_layer()
    assert win.deviation.context["parameter_set"]["phase_sign"] == 1
