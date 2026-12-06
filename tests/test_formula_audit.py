"""
Formula audit of the publication analysis (MI-86).

Two parts:

- every row of ``docs/FORMULA_AUDIT.md`` names a code location (``module:function``) and a test
  (``tests/file.py::test_name``); both must exist, so the audit fails when one disappears;
- number checks of the formulas that had no test before, against values computed by hand.
"""

import ast
import importlib
import re
from pathlib import Path

import numpy as np
import numpy.ma as ma
import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "docs" / "FORMULA_AUDIT.md"
ROW = re.compile(r"^\| *(F\d+) *\|.*\| *`([\w.]+):([\w.]+)` *\| *`(tests/[\w./]+\.py)::(\w+)` *\|", re.M)

WAVELENGTH = 0.6749e-6
DELTA_N = 0.0123


def audit_rows():
    rows = ROW.findall(AUDIT.read_text(encoding="utf-8"))
    assert len(rows) >= 15, "FORMULA_AUDIT.md table not found or too short"
    return rows


@pytest.mark.parametrize("row", audit_rows(), ids=lambda r: r[0])
def test_audit_row_points_to_existing_code_and_test(row):
    _, module, qualname, test_file, test_name = row
    obj = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)  # AttributeError = the code location disappeared
    assert callable(obj)
    tree = ast.parse((ROOT / test_file).read_text(encoding="utf-8"))
    names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert test_name in names, f"{test_file}::{test_name} missing"


def test_audit_ids_are_unique():
    ids = [row[0] for row in audit_rows()]
    assert len(ids) == len(set(ids))


# --- number checks -----------------------------------------------------------


def test_phase_to_height_and_back():
    from mira.processing.phase_retrieval import convert_height_to_phase, convert_phase_to_height

    phase = np.array([[0.0, np.pi], [2 * np.pi, -np.pi / 2]])
    height = convert_phase_to_height(phase, n_resin=1.0 + DELTA_N, n_air=1.0,
                                     wavelength=WAVELENGTH)
    expected = phase * WAVELENGTH / (2 * np.pi * DELTA_N)  # h = φ λ / (2π Δn)
    np.testing.assert_allclose(height, expected, rtol=1e-12)
    in_nm = convert_phase_to_height(phase, n_resin=1.0 + DELTA_N, n_air=1.0,
                                    wavelength=WAVELENGTH, height_unit="nm")
    np.testing.assert_allclose(in_nm, expected * 1e9, rtol=1e-12)
    back = convert_height_to_phase(height, n_resin=1.0 + DELTA_N, n_air=1.0,
                                   wavelength=WAVELENGTH)
    np.testing.assert_allclose(back, phase, rtol=1e-12, atol=1e-15)


def test_height_unit_conversion():
    from mira.processing.phase_retrieval import convert_height_unit

    values = np.array([1.0, 2.5])
    np.testing.assert_allclose(convert_height_unit(values, "µm", "m"), values * 1e-6)
    np.testing.assert_allclose(convert_height_unit(values, "nm", "um"), values * 1e-3)
    assert convert_height_unit(values, "m", "m") is values


def _segmented_pair(noise=0.0):
    """Height (m) and phase (rad) structures of four levels, segmented 2 x 2 alike."""
    from mira.processing.detection import detect_structure
    from mira.processing.segmentation import segment_structure

    levels = np.zeros((120, 120))
    levels[20:60, 20:60], levels[20:60, 60:100] = 1.0, 2.0
    levels[60:100, 20:60], levels[60:100, 60:100] = 3.0, 4.0
    height = levels * 100e-9 + 5e-9  # 5 nm background offset
    rng = np.random.default_rng(86)
    phase = 2 * np.pi * DELTA_N / WAVELENGTH * height + 0.7 + noise * rng.standard_normal(height.shape)
    h = detect_structure(height, pixel_size=(1e-7, 1e-7), threshold_method="manual",
                         threshold_value=50e-9)
    from mira.core.structure import Structure

    # the analysis segments phase and height identically: same mask
    p = Structure(data=ma.masked_array(phase, mask=h.data.mask.copy()), pixel_size=(1e-7, 1e-7))
    segment_structure(h, "grid", (2, 2))
    segment_structure(p, "grid", (2, 2))
    return p, h


def test_segment_statistics_are_background_relative_eroded_means():
    from mira.analysis.segment_data import extract_segment_statistics, make_relative

    _, height = _segmented_pair()
    stats = extract_segment_statistics(height, offset_pixels=3, include_background=True)
    make_relative(stats)
    assert stats[0].mean == pytest.approx(5e-9)  # background first
    relative = [s.mean_relative for s in stats[1:]]
    np.testing.assert_allclose(relative, [100e-9, 200e-9, 300e-9, 400e-9], rtol=1e-9)
    # erosion: a 40 x 40 segment keeps (40 - 2*3)^2 pixels
    assert stats[1].n_pixels == 34 * 34


def test_delta_n_fit_through_the_origin_recovers_delta_n():
    from mira.processing.calibration import calculate_delta_n

    phase, height = _segmented_pair()
    result = calculate_delta_n(phase, height, wavelength=WAVELENGTH, offset_pixels=3)
    # Δn = c λ / (2π), c = Σ φ_i h_i / Σ h_i² over background-relative segment means
    assert result.delta_n == pytest.approx(DELTA_N, rel=1e-9)
    assert result.r_squared == pytest.approx(1.0)
    assert result.n_segments == 5  # background + 4 segments


def test_delta_n_uncertainty_in_quadrature():
    from mira.analysis.sensitivity import propagate_delta_n_uncertainty

    assert propagate_delta_n_uncertainty(0.003, 0.0004) == pytest.approx(np.hypot(0.003, 0.0004))


def test_background_subtraction_uses_the_background_mean():
    from mira.core.structure import Background, Structure
    from mira.processing.phase_retrieval import adjust_background

    data = ma.masked_array(np.full((4, 4), 3.0), mask=np.zeros((4, 4), bool))
    background = Background(data=ma.masked_array(np.array([[1.0, 2.0], [3.0, 2.0]]),
                                                 mask=np.zeros((2, 2), bool)),
                            pixel_size=(1.0, 1.0))
    adjusted = adjust_background(Structure(data=data, pixel_size=(1.0, 1.0)), background)
    np.testing.assert_allclose(adjusted.data.data, 1.0)  # 3 − mean(1, 2, 3, 2)


def test_delta_n_sweep_is_best_at_the_true_delta_n():
    from mira.analysis.sensitivity import sweep_delta_n_sensitivity

    phase, height = _segmented_pair()
    result = sweep_delta_n_sensitivity(phase, height, WAVELENGTH, DELTA_N, 0.0003, 0.0001,
                                       n_points=41, offset_pixels=3)
    # RMSE of φ_i − (2π Δn / λ) h_i is zero at the true Δn (the sweep centre)
    assert result.best_fit_delta_n == pytest.approx(DELTA_N, rel=1e-12)
    assert result.rmse_at_nominal == pytest.approx(0.0, abs=1e-9)
    assert result.delta_n_uncertainty == pytest.approx(np.hypot(0.0003, 0.0001))
