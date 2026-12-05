"""Surface panel (MI-94) and its height-map loader, offscreen."""

import json

import numpy as np
import pytest

from mira.gui.data import load_height_map
from mira.gui.panels.surface import PARAMETERS, SurfacePanel


def _height(n=128, pixel=0.25):
    y, x = np.indices((n, n)) * pixel
    z = 0.4 * np.sin(2 * np.pi * x / 16.0) + 0.03 * np.sin(2 * np.pi * y / 1.0) + 0.02 * x
    z[40:46, 40:46] = np.nan
    return z, (pixel, pixel)


def test_surface_panel_analyse_table_psd_limits_export(qtbot, tmp_path):
    panel = SurfacePanel(operator=lambda: "HR")  # jobs run synchronously
    qtbot.addWidget(panel)
    panel.analyse()
    assert "Open a height map" in panel.info.text()
    z, pixel = _height()
    panel.set_height(z, pixel, source="synthetic")
    assert "36 invalid" in panel.info.text()
    panel.form.set_value(panel.form.value().__class__(l_um=4.0, s_um=0.5))
    panel.analyse()
    result = panel.result
    assert result is not None and panel.table.rowCount() == 3
    assert panel.table.item(2, 0).text() == "roughness"
    assert float(panel.table.item(2, 1 + PARAMETERS.index("Sq")).text()) == pytest.approx(
        result.parameters["roughness"]["Sq"], rel=1e-3)
    low, high = panel.limits.positions()
    assert 10 ** low == pytest.approx(1 / 4.0) and 10 ** high == pytest.approx(1 / 0.5)
    panel.limits._emit()  # a finished drag writes the limits back into the form
    panel.limits.set_positions([np.log10(1 / 8.0), np.log10(1 / 1.0)])
    panel.limits._emit()
    assert panel.form.value().l_um == pytest.approx(8.0) and panel.form.value().s_um == pytest.approx(1.0)
    meta = json.loads((panel.export(tmp_path) / "meta.json").read_text(encoding="utf-8"))
    assert meta["operator"] == "HR" and meta["source"] == "synthetic"
    assert set(meta["parameters"]) == {"primary", "waviness", "roughness"}
    assert "ISO 16610-61" in meta["method"] and meta["limitations"]


def test_surface_panel_shows_invalid_settings(qtbot):
    panel = SurfacePanel()
    qtbot.addWidget(panel)
    z, pixel = _height()
    panel.set_height(z, pixel)
    panel.form.set_value(panel.form.value().__class__(l_um=1.0, s_um=4.0))
    panel.analyse()
    assert panel.result is None and "λs" in panel.info.text()


def test_load_height_map(tmp_path):
    z, pixel = _height(16)
    np.savez(tmp_path / "h.npz", height_um=z, pixel_um=np.array(pixel))
    height, px, source = load_height_map(tmp_path / "h.npz")
    assert px == pixel and np.array_equal(height, z, equal_nan=True) and source.endswith("h.npz")
    np.savez(tmp_path / "bad.npz", height=z)
    with pytest.raises(ValueError, match="height_um"):
        load_height_map(tmp_path / "bad.npz")
