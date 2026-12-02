"""Control-point registration with residual QC (MI-23)."""

import math

import numpy as np
import pytest

from mira.register import (
    OUTLIER_FLOOR_UM,
    OUTLIER_K,
    TileRegistration,
    check_registration,
    fit_control_points,
    registration_from_control_points,
)
from mira.utils.exceptions import ValidationError


def _rotation_yx(angle_rad):
    """Rotation by ``angle_rad`` counter-clockwise in (x, y), written for (y, x)."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, s], [-s, c]])


def _points(n=8, seed=1):
    rng = np.random.default_rng(seed)
    return rng.uniform(-40.0, 40.0, size=(n, 2))


def _transform(a, angle, shift, scale=1.0):
    return scale * a @ _rotation_yx(angle).T + np.asarray(shift)


def test_exact_rigid_transform_is_recovered():
    a = _points()
    angle, shift = math.radians(0.7), (3.2, -1.5)
    fit = fit_control_points(a, _transform(a, angle, shift))
    assert fit.angle_rad == pytest.approx(angle, abs=1e-12)
    assert fit.translation_um == pytest.approx(shift, abs=1e-10)
    assert fit.scale == 1.0 and fit.n_points == 8
    assert fit.rms_um < 1e-10 and not fit.outliers.any()
    assert np.linalg.det(fit.rotation) == pytest.approx(1.0)
    np.testing.assert_allclose(fit.apply(a), _transform(a, angle, shift), atol=1e-10)


def test_noise_gives_the_expected_rms_and_parameters():
    a = _points(n=60, seed=2)
    angle, shift, sigma = math.radians(-1.2), (0.4, 0.9), 0.02  # µm per axis
    b = _transform(a, angle, shift) + np.random.default_rng(3).normal(0, sigma, a.shape)
    fit = fit_control_points(a, b)
    # tolerances: a few standard errors of the fitted parameters
    assert fit.angle_rad == pytest.approx(angle, abs=5e-4)
    assert fit.translation_um == pytest.approx(shift, abs=0.02)
    assert fit.rms_um == pytest.approx(sigma * math.sqrt(2), rel=0.25)
    assert fit.outliers.sum() <= 1


def test_uniform_scale_only_when_allowed():
    a = _points()
    b = _transform(a, math.radians(2.0), (1.0, 2.0), scale=1.01)
    assert fit_control_points(a, b, allow_scale=True).scale == pytest.approx(1.01)
    rigid = fit_control_points(a, b)
    assert rigid.scale == 1.0 and rigid.rms_um > 0.05


def test_a_mirror_is_never_fitted():
    a = _points()
    mirrored = a * np.array([1.0, -1.0])  # x -> -x
    fit = fit_control_points(a, mirrored)
    assert np.linalg.det(fit.rotation) == pytest.approx(1.0)
    assert fit.rms_um > 1.0  # a mirror cannot be explained by a rotation


def test_a_wrong_pair_is_an_outlier():
    a = _points(n=10, seed=4)
    b = _transform(a, 0.0, (2.0, 0.0)) + np.random.default_rng(5).normal(
        0, 0.01, a.shape
    )
    b[6] += (3.0, -2.0)
    fit = fit_control_points(a, b)
    assert np.flatnonzero(fit.outliers).tolist() == [6]
    assert fit.residuals_um[6] == max(fit.residuals_um)
    assert (OUTLIER_K, OUTLIER_FLOOR_UM) == (3.0, 0.01)


@pytest.mark.parametrize("n", [0, 1, 2])
def test_fewer_than_three_pairs_name_the_next_action(n):
    a = _points(n=max(n, 1))[:n]
    with pytest.raises(ValidationError, match="at least three"):
        fit_control_points(a, a)


def test_bad_input_is_refused():
    with pytest.raises(ValidationError, match="same shape"):
        fit_control_points(_points(4), _points(5))
    line = np.column_stack([np.zeros(5), np.arange(5.0)])
    with pytest.raises(ValidationError, match="collinear"):
        fit_control_points(line, line + 1.0)
    bad = _points(4)
    bad[1, 0] = np.nan
    with pytest.raises(ValidationError, match="NaN"):
        fit_control_points(bad, _points(4))


def test_rms_above_the_limit_names_outliers_and_the_next_action():
    a = _points(n=10, seed=6)
    b = a.copy()
    b[2] += (5.0, 0.0)
    with pytest.raises(ValidationError, match=r"outlier points: 2\).*automatic"):
        fit_control_points(a, b, max_rms_um=0.1)
    assert fit_control_points(a, b).rms_um > 0.1  # no limit by default


def test_control_points_check_or_replace_the_automatic_registration():
    reported = _points(n=6, seed=7)
    true_shift = (1.25, -0.75)
    fit = fit_control_points(reported, reported + np.asarray(true_shift))

    replaced = registration_from_control_points(fit)
    assert replaced.method == "control_points" and not replaced.flagged
    assert replaced.shift_um == pytest.approx(true_shift)
    assert replaced.reason is None
    assert replaced.to_record()["shift_um"] == pytest.approx(list(true_shift))

    automatic = TileRegistration(
        shift_um=(1.27, -0.74),
        confidence=0.9,
        method="phase_correlation",
        flagged=False,
        reason=None,
        overlap_px=(100, 100),
    )
    ok, difference = check_registration(automatic, fit, tolerance_um=0.05)
    assert ok and difference == pytest.approx((0.02, 0.01))
    ok, _ = check_registration(automatic, fit, tolerance_um=0.01)
    assert not ok


def test_a_rotated_fit_is_reported_when_used_as_a_shift():
    a = _points()
    fit = fit_control_points(a, _transform(a, math.radians(0.5), (1.0, 1.0)))
    centre = (10.0, -5.0)
    replaced = registration_from_control_points(fit, at_um=centre)
    assert "rotation" in replaced.reason
    expected = _transform(np.array([centre]), math.radians(0.5), (1.0, 1.0))[0]
    assert replaced.shift_um == pytest.approx(tuple(expected - centre))
