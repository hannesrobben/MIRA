"""Zernike decomposition of error and height maps (MI-74).

A thin wrapper around ``offaxisholo.analysis.zernike_decompose`` (OffAxisHolo P15,
Noll order and normalisation, named modes such as ``defocus``, ``astigmatism_0``,
``coma_x``): the Zernike math is not duplicated here. :func:`zernike_analysis` maps a
structure (or a masked map) onto the unit disc — by default the one OffAxisHolo uses:
centre at the centroid of the region, radius = largest distance of a region pixel
from it — and returns a :class:`ZernikeResult`; with ``store=True`` it is kept in
``structure.statistics``.

Needs ``offaxisholo`` (optional dependency of MIRA); without it a clear
``ImportError`` names the package.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ..utils.exceptions import ValidationError

__all__ = ["ZernikeResult", "zernike_analysis"]


@dataclass
class ZernikeResult:
    """Zernike coefficients of one map.

    Attributes
    ----------
    noll : list of int
        Noll indices of the fitted modes.
    names : list of str
        Mode names (``piston``, ``tilt_y``, ``defocus``, ...).
    coefficients : numpy.ndarray
        Coefficients in the unit of the map.
    variance_share : numpy.ndarray
        Share of the fitted variance per mode (piston excluded).
    residual_rms : float
        RMS of the map minus the fitted modes over the region.
    center_px : tuple of float
        ``(y, x)`` centre of the unit disc in pixels.
    radius_px : float
        Radius of the unit disc in pixels.
    n_valid : int
        Pixels used.
    info : dict
    """

    noll: list
    names: list
    coefficients: np.ndarray
    variance_share: np.ndarray
    residual_rms: float
    center_px: tuple
    radius_px: float
    n_valid: int
    info: dict = field(default_factory=dict)

    def coefficient(self, name: str) -> float:
        """Coefficient of the mode ``name`` (``KeyError`` if not fitted)."""
        try:
            return float(self.coefficients[self.names.index(name)])
        except ValueError:
            raise KeyError(f"mode {name!r} not fitted; fitted: {self.names}") from None

    def as_dict(self) -> dict:
        """JSON-ready mapping (coefficients by name)."""
        return {
            "coefficients": {
                n: float(c) for n, c in zip(self.names, self.coefficients, strict=True)
            },
            "variance_share": {
                n: float(v)
                for n, v in zip(self.names, self.variance_share, strict=True)
            },
            "residual_rms": float(self.residual_rms),
            "center_px": list(self.center_px),
            "radius_px": float(self.radius_px),
            "n_valid": int(self.n_valid),
            "info": dict(self.info),
        }


def _values_and_mask(data: Any, mask):
    from ..core.image import ImageData
    from ..core.structure import Structure

    if isinstance(data, Structure):
        return np.asarray(data.data.data, float), (
            data.mask if mask is None else np.asarray(mask, bool)
        )
    if isinstance(data, ImageData):
        values = np.asarray(data.data, float)
    elif isinstance(data, np.ma.MaskedArray):
        values = np.asarray(data.data, float)
        if mask is None:
            mask = ~np.ma.getmaskarray(data)
    else:
        values = np.asarray(data, float)
    if values.ndim != 2:
        raise ValidationError(f"A 2-D map is needed, not shape {values.shape}.")
    region = np.ones(values.shape, bool) if mask is None else np.asarray(mask, bool)
    return values, region


def zernike_analysis(
    data: Any,
    mask=None,
    *,
    n_modes: int = 15,
    center: Optional[tuple] = None,
    radius: Optional[float] = None,
    store: bool = False,
    statistic_name: str = "zernike",
    info: Optional[dict] = None,
) -> ZernikeResult:
    """Zernike decomposition of a map over a region (thin wrapper, see module doc).

    Parameters
    ----------
    data : array_like, numpy.ma.MaskedArray, ImageData or Structure
        The map (height, phase or error); a structure uses its mask.
    mask : array_like of bool, optional
        Region (aperture); default the structure / masked-array mask, else all.
    n_modes : int, optional
        Number of Noll modes (default 15).
    center, radius : optional
        Unit disc ``(y, x)`` / radius in pixels; default the centroid of the
        region and the largest distance of a region pixel from it.
    store : bool, optional
        Keep the result in ``data.statistics[statistic_name]`` (structures only).
    statistic_name : str, optional
    info : dict, optional

    Returns
    -------
    ZernikeResult

    Raises
    ------
    ImportError
        ``offaxisholo`` is not installed.
    ValidationError
        Empty region or not a 2-D map; ``store`` for something that is not a
        structure.
    """
    try:
        from offaxisholo.analysis import zernike_decompose
    except ImportError as exc:
        raise ImportError(
            "zernike_analysis needs offaxisholo (offaxisholo.analysis, P15)."
        ) from exc
    values, region = _values_and_mask(data, mask)
    if not region.any():
        raise ValidationError("The region is empty.")
    try:
        fit = zernike_decompose(
            values, mask=region, n_modes=n_modes, center=center, radius=radius
        )
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    result = ZernikeResult(
        noll=[int(n) for n in fit.noll],
        names=list(fit.names),
        coefficients=np.asarray(fit.coefficients, float),
        variance_share=np.asarray(fit.variance_share, float),
        residual_rms=float(fit.residual_rms),
        center_px=(float(fit.center[0]), float(fit.center[1])),
        radius_px=float(fit.radius),
        n_valid=int(fit.n_valid),
        info=dict(info or {}),
    )
    if store:
        from ..core.structure import Structure

        if not isinstance(data, Structure):
            raise ValidationError("store=True needs a Structure.")
        data.add_statistic(statistic_name, result)
    return result
