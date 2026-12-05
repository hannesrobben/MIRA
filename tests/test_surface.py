"""Areal surface metrology (MI-85): analytic test surfaces for every function of ``mira.surface``."""

import math

import numpy as np
import pytest

from mira import surface
from mira.utils.exceptions import ValidationError

PIXEL = (0.5, 0.5)


def grid(n=128, pixel=PIXEL):
    y, x = np.indices((n, n), dtype=float)
    return y * pixel[0], x * pixel[1]


# -------------------------------------------------------------------------------- parameters
def test_areal_parameters_of_a_sine_surface():
    _, x = grid(256)
    amplitude, period = 0.3, 16.0  # 256 px × 0.5 µm = 8 full periods
    z = amplitude * np.sin(2 * np.pi * x / period)
    p = surface.areal_parameters(z)
    # 32 samples per period: the discrete mean of |sin| is 0.3 % below 2/π (sampling, not the formula)
    assert p["Sa"] == pytest.approx(2 * amplitude / math.pi, rel=5e-3)
    assert p["Sq"] == pytest.approx(amplitude / math.sqrt(2), rel=1e-3)
    assert p["Sz"] == pytest.approx(2 * amplitude, rel=1e-3)
    assert p["Ssk"] == pytest.approx(0.0, abs=1e-6) and p["Sku"] == pytest.approx(1.5, rel=1e-3)


def test_areal_parameters_respect_the_mask_and_skewness_sign():
    rng = np.random.default_rng(0)
    z = rng.exponential(1.0, (64, 64))  # long tail upwards: Ssk > 0, Sku > 3
    p = surface.areal_parameters(z)
    assert p["Ssk"] == pytest.approx(2.0, abs=0.3) and p["Sku"] > 5
    mask = np.zeros_like(z, bool)
    mask[:10, :10] = True
    assert surface.areal_parameters(z, mask)["n_pixels"] == 100
    with pytest.raises(ValidationError):
        surface.areal_parameters(z, np.zeros_like(mask))


# -------------------------------------------------------------------------------------- PSD
def test_areal_psd_satisfies_parseval_and_peaks_at_the_sine():
    _, x = grid(128)
    z = 0.2 * np.sin(2 * np.pi * x / 8.0) + np.random.default_rng(1).normal(0, 0.01, x.shape)
    fy, fx, psd = surface.areal_psd(z, PIXEL)
    area = (fy[1] - fy[0]) * (fx[1] - fx[0])
    assert np.sum(psd) * area == pytest.approx(np.mean((z - z.mean()) ** 2), rel=1e-9)
    iy, ix = np.unravel_index(np.argmax(psd), psd.shape)
    assert abs(fx[ix]) == pytest.approx(1 / 8.0) and fy[iy] == 0


def test_areal_psd_with_a_mask_keeps_the_mean_square():
    rng = np.random.default_rng(2)
    z = rng.normal(0, 0.1, (96, 96))
    roi = surface.circular_roi(z.shape)
    fy, fx, psd = surface.areal_psd(z, PIXEL, mask=roi)
    area = (fy[1] - fy[0]) * (fx[1] - fx[0])
    assert np.sum(psd) * area == pytest.approx(np.mean((z[roi] - z[roi].mean()) ** 2), rel=1e-9)


# --------------------------------------------------------------------------------- filters
@pytest.mark.parametrize("ratio, expected", [(1.0, 0.5), (2.0, math.exp(-math.pi * (surface.ALPHA / 2) ** 2)),
                                             (0.5, math.exp(-math.pi * (surface.ALPHA * 2) ** 2))])
def test_gaussian_filter_transmission_follows_iso_16610_61(ratio, expected):
    # Transmission of the mean line: exp(−π (α λc / λ)²); 50 % at λ = λc.
    n, pixel = 512, (0.25, 0.25)
    _, x = grid(n, pixel)
    cutoff = 16.0
    wavelength = cutoff * ratio
    z = np.cos(2 * np.pi * x / wavelength)
    filtered = surface.gaussian_filter(z, cutoff, pixel)
    centre = filtered[n // 2, n // 4: 3 * n // 4]  # away from the border
    amplitude = 0.5 * (centre.max() - centre.min())
    assert amplitude == pytest.approx(expected, abs=0.01)


def test_gaussian_filter_keeps_a_constant_up_to_the_border_and_over_holes():
    z = np.full((64, 64), 3.0)
    mask = np.ones_like(z, bool)
    mask[20:30, 20:30] = False
    z[~mask] = 100.0  # must not leak in
    filtered = surface.gaussian_filter(z, 10.0, PIXEL, mask=mask)
    assert np.allclose(filtered, 3.0)


def test_separate_splits_waviness_and_roughness():
    n = 512
    pixel = (0.25, 0.25)
    _, x = grid(n, pixel)
    long_wave = 1.0 * np.sin(2 * np.pi * x / 64.0)    # λ = 8 λc → waviness
    short_wave = 0.1 * np.sin(2 * np.pi * x / 2.0)    # λ = λc / 4 → roughness
    bands = surface.separate(long_wave + short_wave, pixel, l_um=8.0)
    centre = slice(n // 4, 3 * n // 4)
    assert np.abs(bands.waviness[n // 2, centre] - long_wave[n // 2, centre]).max() < 0.02
    assert np.abs(bands.roughness[n // 2, centre] - short_wave[n // 2, centre]).max() < 0.02
    assert np.allclose(bands.primary, long_wave + short_wave)
    s_filtered = surface.separate(short_wave, pixel, s_um=8.0)
    assert np.abs(s_filtered.primary[n // 2, centre]).max() < 0.01  # the S filter removes small scales
    with pytest.raises(ValidationError):
        surface.separate(short_wave, pixel, s_um=8.0, l_um=2.0)


# ------------------------------------------------------------------------------------ form
def test_remove_plane_and_polynomial():
    y, x = grid(64)
    plane = 0.3 + 0.02 * x - 0.01 * y
    residual, fit = surface.remove_form(plane, PIXEL, kind="plane")
    assert np.abs(residual).max() < 1e-10 and fit.rms_residual_um < 1e-10
    quadratic = plane + 0.001 * x * y - 0.002 * y**2
    residual, fit = surface.remove_form(quadratic, PIXEL, kind="polynomial", degree=2)
    assert np.abs(residual).max() < 1e-9 and len(fit.coefficients) == 6


def test_remove_sphere_recovers_radius_and_ignores_masked_pixels():
    y, x = grid(64)
    radius = 200.0
    cx, cy = 15.0, 17.0
    cap = np.sqrt(radius**2 - (x - cx) ** 2 - (y - cy) ** 2) - radius + 2.0
    mask = np.ones_like(cap, bool)
    cap_with_defect = cap.copy()
    cap_with_defect[5:10, 5:10] += 5.0
    mask[5:10, 5:10] = False
    residual, fit = surface.remove_form(cap_with_defect, PIXEL, kind="sphere", mask=mask)
    assert fit.coefficients["radius_um"] == pytest.approx(radius, rel=1e-6)
    assert fit.coefficients["cap"] == "upper"
    assert np.abs(residual[mask]).max() < 1e-6
    assert residual[7, 7] == pytest.approx(5.0, abs=1e-6)


def test_remove_form_refuses_unknown_kind():
    with pytest.raises(ValidationError):
        surface.remove_form(np.zeros((8, 8)), PIXEL, kind="cone")


# ------------------------------------------------------------------------------ hole filling
def test_laplace_filling_reproduces_a_harmonic_surface():
    y, x = grid(48)
    harmonic = 0.1 * x + 0.05 * y + 0.002 * (x**2 - y**2)  # ∇² = 0 (discrete Laplacian exact for quadratics)
    z = harmonic.copy()
    z[10:20, 15:30] = np.nan
    filled, filled_mask = surface.fill_holes_laplace(z)
    assert filled_mask.sum() == 150
    assert np.abs(filled - harmonic).max() < 1e-9


def test_laplace_filling_at_the_border_and_without_holes():
    z = np.ones((20, 20))
    z[0:5, 0:5] = np.nan  # touches the border: Neumann there
    filled, filled_mask = surface.fill_holes_laplace(z)
    assert np.allclose(filled, 1.0) and filled_mask.sum() == 25
    same, none = surface.fill_holes_laplace(np.ones((4, 4)))
    assert not none.any() and np.allclose(same, 1.0)
    with pytest.raises(ValidationError):
        surface.fill_holes_laplace(np.full((4, 4), np.nan))


def test_circular_roi():
    roi = surface.circular_roi((11, 11))
    assert roi[5, 5] and not roi[0, 0] and roi.sum() == pytest.approx(math.pi * 5.5**2, rel=0.1)


# -------------------------------------------------------------------------------- pipeline
def test_analyse_separates_bands_and_excludes_filled_pixels():
    n, pixel = 256, (0.25, 0.25)
    y, x = grid(n, pixel)
    long_wave = 0.5 * np.sin(2 * np.pi * x / 32.0)
    short_wave = 0.05 * np.sin(2 * np.pi * y / 1.0)
    z = 1.0 + 0.01 * x + long_wave + short_wave
    z[100:110, 100:110] = np.nan
    result = surface.analyse(z, pixel, form="plane", l_um=4.0, roi="circle", roi_radius_fraction=0.6)
    assert not result.valid[105, 105] and result.valid[n // 2 + 20, n // 2]
    rough = result.parameters["roughness"]
    assert rough["Sq"] == pytest.approx(0.05 / math.sqrt(2), rel=0.1)
    assert result.parameters["waviness"]["Sq"] > 5 * rough["Sq"]
    assert result.psd_freq_per_um.shape == result.psd_um4.shape
    assert result.settings["l_um"] == 4.0 and result.form.kind == "plane"
    with pytest.raises(ValidationError):
        surface.analyse(z, pixel, roi="square")


def test_analyse_without_hole_filling_keeps_nans_out():
    z = np.random.default_rng(3).normal(0, 0.1, (64, 64))
    z[:5] = np.nan
    result = surface.analyse(z, PIXEL, fill_holes=False, form=None, l_um=5.0)
    assert result.parameters["primary"]["n_pixels"] == 59 * 64
    assert result.form is None
