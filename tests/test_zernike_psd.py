"""Zernike decomposition (MI-74) and radial PSD (MI-75) of maps."""

import numpy as np
import pytest

from mira.analysis.spectral import PSDResult, radial_psd_analysis
from mira.core.structure import Structure
from mira.noise import radial_psd as mira_radial_psd
from mira.utils.exceptions import ValidationError


def disc(n=64, radius=28):
    y, x = np.mgrid[0:n, 0:n]
    return (y - (n - 1) / 2) ** 2 + (x - (n - 1) / 2) ** 2 <= radius**2


# ------------------------------------------------------------------ MI-75
def test_psd_of_a_sine_peaks_at_its_frequency():
    n, pixel = 128, 0.1
    x = np.arange(n) * pixel
    period_um = 1.6
    values = np.tile(np.sin(2 * np.pi * x / period_um), (n, 1))
    result = radial_psd_analysis(values, (pixel, pixel), n_bins=48, detrend="piston")
    assert isinstance(result, PSDResult) and result.psd.shape == (48,)
    peak = result.freq_per_um[np.nanargmax(result.psd)]
    assert peak == pytest.approx(1 / period_um, rel=0.1)
    assert result.half_power_freq_per_um == pytest.approx(1 / period_um, rel=0.1)
    assert result.as_dict()["pixel_um"] == [pixel, pixel]


def test_psd_equals_the_minimal_mira_implementation_on_a_masked_map():
    rng = np.random.default_rng(1)
    values = rng.standard_normal((64, 64))
    mask = disc()
    result = radial_psd_analysis(values, (0.2, 0.2), mask, n_bins=16)
    freq, psd = mira_radial_psd(values, (0.2, 0.2), mask, n_bins=16)
    np.testing.assert_allclose(result.freq_per_um, freq)
    np.testing.assert_allclose(result.psd, psd, rtol=1e-9, equal_nan=True)


def test_psd_takes_structures_and_masked_arrays():
    rng = np.random.default_rng(2)
    data = rng.standard_normal((32, 32))
    mask = disc(32, 12)
    structure = Structure.from_mask(data, mask, pixel_size=(0.3, 0.3))
    from_structure = radial_psd_analysis(structure, n_bins=8)
    from_masked = radial_psd_analysis(
        np.ma.masked_array(data, ~mask), (0.3, 0.3), n_bins=8
    )
    np.testing.assert_allclose(from_structure.psd, from_masked.psd, equal_nan=True)
    with pytest.raises(ValidationError):
        radial_psd_analysis(data)  # no pixel size for a plain array


# ------------------------------------------------------------------ MI-74
def test_zernike_finds_defocus_and_astigmatism_on_a_structure():
    pytest.importorskip("offaxisholo.analysis")
    from offaxisholo.analysis import zernike_map

    from mira.analysis.wavefront import zernike_analysis

    n = 64
    mask = disc(n)
    center, radius = ((n - 1) / 2, (n - 1) / 2), 28.0
    coefficients = np.zeros(15)
    coefficients[3], coefficients[5] = 0.8, -0.3  # Noll 4 defocus, Noll 6 astigmatism
    values = zernike_map(coefficients, (n, n), center=center, radius=radius)
    structure = Structure.from_mask(values, mask)
    result = zernike_analysis(structure, store=True)
    assert result.coefficient("defocus") == pytest.approx(0.8, abs=0.02)
    assert abs(result.coefficients[5]) == pytest.approx(0.3, abs=0.02)
    assert result.residual_rms < 0.02 and structure.statistics["zernike"] is result
    assert result.as_dict()["coefficients"]["defocus"] == pytest.approx(0.8, abs=0.02)
    with pytest.raises(KeyError):
        result.coefficient("no_such_mode")
    with pytest.raises(ValidationError):
        zernike_analysis(values, store=True)  # only structures store
    with pytest.raises(ValidationError):
        zernike_analysis(values, mask=np.zeros((n, n), bool))


def test_plots_return_figures():
    import matplotlib

    matplotlib.use("Agg")
    from mira.visualization.plotter_stats import plot_radial_psd, plot_zernike_modes

    rng = np.random.default_rng(3)
    psd = radial_psd_analysis(rng.standard_normal((32, 32)), (0.1, 0.1), n_bins=8)
    assert plot_radial_psd(psd, reference_slopes=(-2,)).axes
    pytest.importorskip("offaxisholo.analysis")
    from mira.analysis.wavefront import zernike_analysis

    fit = zernike_analysis(rng.standard_normal((32, 32)), mask=disc(32, 14), n_modes=6)
    assert plot_zernike_modes(fit).axes
