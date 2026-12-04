"""Radial power spectral density of error and height maps (MI-75).

A thin wrapper around ``offaxisholo.analysis.radial_psd`` (OffAxisHolo P15): the PSD
math lives there. :func:`radial_psd_analysis` takes a NumPy array, an
:class:`~mira.core.image.ImageData` or a :class:`~mira.core.structure.Structure`
(the structure mask becomes the region) and returns a :class:`PSDResult` with the
half-power frequency. Without ``offaxisholo`` installed the minimal implementation
of :func:`mira.noise.radial_psd` is used; both have the same normalisation (the
integral of the 2-D PSD over frequency equals the variance, Parseval; equal within
1e-9 on a masked real map, OffAxisHolo P15).

Units: frequency in 1/µm, PSD in (unit of the map)² · µm².
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from ..utils.exceptions import ValidationError

__all__ = ["PSDResult", "radial_psd_analysis"]


@dataclass
class PSDResult:
    """Radially averaged PSD of one map.

    Attributes
    ----------
    freq_per_um : numpy.ndarray
        Bin centres in 1/µm.
    psd : numpy.ndarray
        Mean power per bin in (unit)² · µm² (NaN for empty bins).
    pixel_um : tuple of float
        ``(y, x)`` pixel size used.
    n_bins : int
    detrend : str
    half_power_freq_per_um : float or None
        Frequency below which half of the power lies (integral over the
        annuli, 2π f · PSD · df); None when the power is zero.
    source : str
        ``"offaxisholo"`` or ``"mira.noise"`` (the implementation used).
    info : dict
        Free metadata (e.g. the structure name).
    """

    freq_per_um: np.ndarray
    psd: np.ndarray
    pixel_um: tuple
    n_bins: int
    detrend: str
    half_power_freq_per_um: Optional[float]
    source: str
    info: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        """JSON-ready mapping."""
        return {
            "freq_per_um": self.freq_per_um.tolist(),
            "psd": [None if not np.isfinite(v) else float(v) for v in self.psd],
            "pixel_um": list(self.pixel_um),
            "n_bins": self.n_bins,
            "detrend": self.detrend,
            "half_power_freq_per_um": self.half_power_freq_per_um,
            "source": self.source,
            "info": dict(self.info),
        }


def _inputs(data: Any, pixel_um, mask):
    """Values, (y, x) pixel size and mask from an array, ImageData or Structure."""
    from ..core.image import ImageData
    from ..core.structure import Structure

    if isinstance(data, Structure):
        values = np.asarray(data.data.data, dtype=float)
        region = data.mask if mask is None else np.asarray(mask, dtype=bool)
        size = data.pixel_size[::-1]  # Structure keeps (x, y)
    elif isinstance(data, ImageData):
        values = np.asarray(data.data, dtype=float)
        region = None if mask is None else np.asarray(mask, dtype=bool)
        size = data.pixel_size[::-1]  # ImageData keeps (width, height) = (x, y)
    elif isinstance(data, np.ma.MaskedArray):
        values = np.asarray(data.data, dtype=float)
        region = ~np.ma.getmaskarray(data) if mask is None else np.asarray(mask, bool)
        size = None
    else:
        values = np.asarray(data, dtype=float)
        region = None if mask is None else np.asarray(mask, dtype=bool)
        size = None
    if pixel_um is not None:
        size = pixel_um
    if size is None:
        raise ValidationError("pixel_um (y, x) is needed for a plain array.")
    if values.ndim != 2:
        raise ValidationError(f"A 2-D map is needed, not shape {values.shape}.")
    return values, (float(size[0]), float(size[1])), region


def _half_power(freq: np.ndarray, psd: np.ndarray) -> Optional[float]:
    valid = np.isfinite(psd)
    if not valid.any():
        return None
    f, p = freq[valid], psd[valid]
    power = np.cumsum(2 * np.pi * f * p)
    if power[-1] <= 0:
        return None
    return float(np.interp(0.5 * power[-1], power, f))


def radial_psd_analysis(
    data: Any,
    pixel_um: Optional[Sequence[float]] = None,
    mask=None,
    *,
    n_bins: int = 32,
    detrend: str = "plane",
    info: Optional[dict] = None,
) -> PSDResult:
    """Radial PSD of a real map (height, phase or error map).

    Parameters
    ----------
    data : array_like, numpy.ma.MaskedArray, ImageData or Structure
        The map; a structure uses its mask as region, a masked array its
        unmasked pixels.
    pixel_um : sequence of float, optional
        ``(y, x)`` pixel size in µm; required for plain arrays, overrides the
        pixel size of an ImageData / Structure.
    mask : array_like of bool, optional
        Region used (True = used); overrides the structure / masked-array mask.
    n_bins : int, optional
    detrend : {"none", "piston", "plane"}, optional
    info : dict, optional
        Stored in the result.

    Returns
    -------
    PSDResult

    Raises
    ------
    ValidationError
        No pixel size for a plain array, or not a 2-D map.
    """
    values, size, region = _inputs(data, pixel_um, mask)
    try:
        from offaxisholo.analysis import radial_psd

        source = "offaxisholo"
    except ImportError:
        from ..noise import radial_psd

        source = "mira.noise"
    freq, psd = radial_psd(values, size, region, n_bins=n_bins, detrend=detrend)
    freq, psd = np.asarray(freq, float), np.asarray(psd, float)
    return PSDResult(
        freq_per_um=freq,
        psd=psd,
        pixel_um=size,
        n_bins=int(n_bins),
        detrend=detrend,
        half_power_freq_per_um=_half_power(freq, psd),
        source=source,
        info=dict(info or {}),
    )
