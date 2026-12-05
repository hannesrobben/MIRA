"""Areal surface metrology of height maps (MI-85; ISO 16610-61, ISO 25178-2).

Pure functions on height maps in µm with the pixel size ``(y, x)`` in µm (axis 0 = y, axis 1 = x):

- :func:`fill_holes_laplace`: fills invalid pixels by solving the Laplace equation with the valid pixels as
  boundary values (Neumann at the array border); returns the mask of filled pixels so that statistics can
  exclude them.
- :func:`remove_form`: least-squares form removal: ``"plane"``, ``"polynomial"`` (total degree ``degree``) or
  ``"sphere"`` (algebraic sphere fit, then the sphere cap on the side of the data).
- :func:`gaussian_filter`: the areal Gaussian filter of ISO 16610-61 with the nesting index (cut-off
  wavelength) ``cutoff_um``: weighting function ``s(r) = 1/(α² λc²) · exp(−π r² / (α λc)²)``,
  ``α = √(ln 2 / π)``, i.e. a separable Gaussian with ``σ = α λc / √(2π)``; amplitude transmission 50 % at
  ``λc``. The kernel is truncated at ``±λc``. **Edge handling:** normalised convolution: the kernel is
  renormalised over the valid pixels inside the array (pixels outside the mask or the array get weight 0),
  so a constant surface stays constant up to the border and no zeros are pulled in. This is the
  renormalisation approach for end effects (ISO 16610-28 discusses the alternatives); the values within
  ``λc / 2`` of the border or of a large hole are less reliable than in the interior.
- :func:`separate`: S filter (``s_um``, removes small scales) and L filter (``l_um``) → primary (SF)
  surface, waviness (L-filtered) and roughness (SF − L, an SL surface).
- :func:`areal_parameters`: Sa, Sq, Sp, Sv, Sz, Ssk, Sku of ISO 25178-2 over a mask (about the mean
  plane of the region; form and filtering are the caller's choice).
- :func:`areal_psd`: 2-D power spectral density normalised so that ``Σ PSD · Δfx · Δfy`` equals the
  mean square of the (masked, mean-removed) surface (Parseval); :func:`mira.noise.radial_psd` gives the
  radial average with the same normalisation.
- :func:`circular_roi`: circular region of interest (instead of the largest rectangle).

ConfocalStudio (the colleague's code, adapted, not copied) separated waviness and roughness with a hard
FFT band split; that is not the ISO Gaussian filter, so its numbers are not comparable with commercial
instruments. Taken over as ideas: Laplace hole filling, form fit, PSD normalisation, circular ROI.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .utils.exceptions import ValidationError

__all__ = [
    "ALPHA",
    "FormFit",
    "SurfaceBands",
    "SurfaceResult",
    "analyse",
    "areal_parameters",
    "areal_psd",
    "circular_roi",
    "fill_holes_laplace",
    "gaussian_filter",
    "remove_form",
    "separate",
]

#: ISO 16610-61 constant α = √(ln 2 / π) (50 % amplitude transmission at the cut-off).
ALPHA = math.sqrt(math.log(2.0) / math.pi)


def _pixel(pixel_um: Sequence[float]) -> tuple[float, float]:
    py, px = (float(v) for v in pixel_um)
    if py <= 0 or px <= 0:
        raise ValidationError(f"pixel size must be positive; got {(py, px)}.")
    return py, px


def _mask(z: np.ndarray, mask) -> np.ndarray:
    valid = np.isfinite(z)
    if mask is not None:
        mask = np.asarray(mask, bool)
        if mask.shape != z.shape:
            raise ValidationError(f"mask {mask.shape} does not match data {z.shape}.")
        valid &= mask
    return valid


# ------------------------------------------------------------------------------------ regions
def circular_roi(shape: Sequence[int], center_px: Optional[Sequence[float]] = None,
                 radius_px: Optional[float] = None) -> np.ndarray:
    """Boolean disc of ``radius_px`` around ``center_px = (row, col)`` (default: centre, largest disc)."""
    ny, nx = (int(v) for v in shape)
    cy, cx = center_px if center_px is not None else ((ny - 1) / 2.0, (nx - 1) / 2.0)
    radius = radius_px if radius_px is not None else min(ny, nx) / 2.0
    y, x = np.indices((ny, nx))
    return (y - cy) ** 2 + (x - cx) ** 2 <= radius**2


# ------------------------------------------------------------------------------- hole filling
def fill_holes_laplace(z, valid=None) -> tuple[np.ndarray, np.ndarray]:
    """Fill invalid pixels with the solution of the Laplace equation.

    Parameters
    ----------
    z : array_like
        Height map; NaN marks invalid pixels.
    valid : array_like of bool, optional
        Valid pixels (default: finite values).

    Returns
    -------
    filled : numpy.ndarray
        Height map with the holes filled (valid pixels unchanged).
    filled_mask : numpy.ndarray
        True where a pixel was filled.

    Raises
    ------
    ValidationError
        If no pixel is valid.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    z = np.asarray(z, float)
    valid = _mask(z, valid)
    if not valid.any():
        raise ValidationError("no valid pixel to fill from.")
    holes = ~valid
    out = np.where(valid, z, 0.0)
    if not holes.any():
        return out, holes
    ny, nx = z.shape
    index = -np.ones(z.shape, int)
    hy, hx = np.nonzero(holes)
    index[hy, hx] = np.arange(hy.size)
    rows, cols, vals = [], [], []
    rhs = np.zeros(hy.size)
    diagonal = np.zeros(hy.size)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ny_, nx_ = hy + dy, hx + dx
        inside = (ny_ >= 0) & (ny_ < ny) & (nx_ >= 0) & (nx_ < nx)  # Neumann at the border: no term outside
        diagonal += inside
        k = np.nonzero(inside)[0]
        neighbour_hole = holes[ny_[k], nx_[k]]
        hole_k = k[neighbour_hole]
        rows.append(hole_k)
        cols.append(index[ny_[hole_k], nx_[hole_k]])
        vals.append(-np.ones(hole_k.size))
        known_k = k[~neighbour_hole]
        np.add.at(rhs, known_k, out[ny_[known_k], nx_[known_k]])
    rows.append(np.arange(hy.size))
    cols.append(np.arange(hy.size))
    vals.append(diagonal)
    matrix = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(hy.size, hy.size)).tocsr()
    # A hole region with no valid neighbour at all would be singular; _mask guarantees valid pixels exist,
    # and every connected hole region touches a valid pixel or is the whole array minus valid pixels.
    out[hy, hx] = spsolve(matrix, rhs)
    return out, holes


# -------------------------------------------------------------------------------------- form
@dataclass
class FormFit:
    """Removed form: kind, coefficients and RMS of the residual over the fitted pixels (µm)."""

    kind: str
    coefficients: dict
    rms_residual_um: float
    form: np.ndarray = field(repr=False)


def _coordinates(shape, pixel_um):
    py, px = _pixel(pixel_um)
    y, x = np.indices(shape, dtype=float)
    return (y - (shape[0] - 1) / 2.0) * py, (x - (shape[1] - 1) / 2.0) * px


def remove_form(z, pixel_um: Sequence[float], *, kind: str = "plane", degree: int = 2,
                mask=None) -> tuple[np.ndarray, FormFit]:
    """Subtract a least-squares form fitted over ``mask``.

    Parameters
    ----------
    z : array_like
        Height map in µm.
    pixel_um : sequence of float
        Pixel size ``(y, x)`` in µm (coordinates are centred on the array).
    kind : {"plane", "polynomial", "sphere"}
    degree : int
        Total degree of the polynomial (``kind="polynomial"``).
    mask : array_like of bool, optional
        Pixels used for the fit (default: finite values).

    Returns
    -------
    residual : numpy.ndarray
        ``z − form`` on the whole array.
    fit : FormFit
        For a sphere: centre ``(x0_um, y0_um, z0_um)`` and ``radius_um``.
    """
    z = np.asarray(z, float)
    valid = _mask(z, mask)
    y, x = _coordinates(z.shape, pixel_um)
    xs, ys, zs = x[valid], y[valid], z[valid]
    if kind in ("plane", "polynomial"):
        order = 1 if kind == "plane" else int(degree)
        terms = [(i, j) for total in range(order + 1) for i in range(total + 1) for j in [total - i]]
        design = np.column_stack([xs**i * ys**j for i, j in terms])
        if valid.sum() < len(terms):
            raise ValidationError(f"{kind} of degree {order} needs at least {len(terms)} valid pixels.")
        coef, *_ = np.linalg.lstsq(design, zs, rcond=None)
        form = sum(c * x**i * y**j for c, (i, j) in zip(coef, terms))
        coefficients = {f"x{i}y{j}": float(c) for c, (i, j) in zip(coef, terms)}
    elif kind == "sphere":
        if valid.sum() < 4:
            raise ValidationError("a sphere fit needs at least 4 valid pixels.")
        # x² + y² + z² = 2 x0 x + 2 y0 y + 2 z0 z + (R² − x0² − y0² − z0²)
        design = np.column_stack([2 * xs, 2 * ys, 2 * zs, np.ones(xs.size)])
        sol, *_ = np.linalg.lstsq(design, xs**2 + ys**2 + zs**2, rcond=None)
        x0, y0, z0, c = sol
        radius = math.sqrt(max(c + x0**2 + y0**2 + z0**2, 0.0))
        sign = 1.0 if np.mean(zs) >= z0 else -1.0  # the cap on the side of the data
        root = np.sqrt(np.clip(radius**2 - (x - x0) ** 2 - (y - y0) ** 2, 0.0, None))
        form = z0 + sign * root
        coefficients = {"x0_um": float(x0), "y0_um": float(y0), "z0_um": float(z0), "radius_um": radius,
                        "cap": "upper" if sign > 0 else "lower"}
    else:
        raise ValidationError(f"kind must be 'plane', 'polynomial' or 'sphere'; got {kind!r}.")
    residual = z - form
    rms = float(np.sqrt(np.mean(residual[valid] ** 2)))
    return residual, FormFit(kind, coefficients, rms, form)


# ------------------------------------------------------------------------------- filtering
def gaussian_filter(z, cutoff_um: float, pixel_um: Sequence[float], *, mask=None) -> np.ndarray:
    """ISO 16610-61 areal Gaussian filter (mean surface for the nesting index ``cutoff_um``).

    Parameters
    ----------
    z : array_like
        Height map in µm.
    cutoff_um : float
        Nesting index λc in µm (50 % amplitude transmission).
    pixel_um : sequence of float
        Pixel size ``(y, x)`` in µm.
    mask : array_like of bool, optional
        Valid pixels; invalid pixels get weight 0 (normalised convolution, see the module docstring).

    Returns
    -------
    numpy.ndarray
        The filtered (long-wavelength) surface; NaN where no valid pixel lies within the kernel.
    """
    from scipy.ndimage import gaussian_filter as _gauss

    if cutoff_um <= 0:
        raise ValidationError(f"cutoff_um must be positive; got {cutoff_um}.")
    z = np.asarray(z, float)
    valid = _mask(z, mask)
    py, px = _pixel(pixel_um)
    sigma_um = ALPHA * cutoff_um / math.sqrt(2 * math.pi)
    sigma = (sigma_um / py, sigma_um / px)
    truncate = cutoff_um / sigma_um  # kernel half-width = λc
    weights = valid.astype(float)
    numerator = _gauss(np.where(valid, z, 0.0), sigma, mode="constant", cval=0.0, truncate=truncate)
    denominator = _gauss(weights, sigma, mode="constant", cval=0.0, truncate=truncate)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 1e-12, numerator / denominator, np.nan)


@dataclass
class SurfaceBands:
    """Primary (SF), waviness (L-filtered) and roughness (SL) surfaces with the filter settings."""

    primary: np.ndarray
    waviness: np.ndarray
    roughness: np.ndarray
    s_um: Optional[float]
    l_um: Optional[float]


def separate(z, pixel_um: Sequence[float], *, s_um: Optional[float] = None, l_um: Optional[float] = None,
             mask=None) -> SurfaceBands:
    """S and L filter: ``primary = S(z)``, ``waviness = L(primary)``, ``roughness = primary − waviness``.

    Without ``s_um`` the primary surface is ``z``; without ``l_um`` waviness is zero.
    """
    z = np.asarray(z, float)
    if s_um is not None and l_um is not None and s_um >= l_um:
        raise ValidationError(f"s_um ({s_um}) must be smaller than l_um ({l_um}).")
    primary = gaussian_filter(z, s_um, pixel_um, mask=mask) if s_um is not None else z.copy()
    waviness = gaussian_filter(primary, l_um, pixel_um, mask=mask) if l_um is not None else np.zeros_like(z)
    return SurfaceBands(primary, waviness, primary - waviness, s_um, l_um)


# ------------------------------------------------------------------------------- parameters
def areal_parameters(z, mask=None) -> dict:
    """ISO 25178-2 height parameters over ``mask`` about the mean of the region (µm).

    Returns ``{"Sa", "Sq", "Sp", "Sv", "Sz", "Ssk", "Sku", "n_pixels"}``; Ssk and Sku are dimensionless.
    """
    z = np.asarray(z, float)
    valid = _mask(z, mask)
    if not valid.any():
        raise ValidationError("no valid pixel for the areal parameters.")
    values = z[valid] - z[valid].mean()
    sq = float(np.sqrt(np.mean(values**2)))
    sp, sv = float(values.max()), float(-values.min())
    return {
        "Sa": float(np.mean(np.abs(values))),
        "Sq": sq,
        "Sp": sp,
        "Sv": sv,
        "Sz": sp + sv,
        "Ssk": float(np.mean(values**3) / sq**3) if sq > 0 else 0.0,
        "Sku": float(np.mean(values**4) / sq**4) if sq > 0 else 0.0,
        "n_pixels": int(valid.sum()),
    }


def areal_psd(z, pixel_um: Sequence[float], *, mask=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2-D PSD (µm² · µm², centred) with ``Σ PSD · Δfx · Δfy = mean square`` of the masked surface.

    The mean of the valid pixels is removed, invalid pixels are set to 0 and the power is divided by the
    valid fraction (as :func:`mira.noise.radial_psd`).

    Returns
    -------
    fy_per_um, fx_per_um : numpy.ndarray
        Centred frequency axes in 1/µm.
    psd : numpy.ndarray
        ``(ny, nx)`` PSD, zero frequency at ``(ny // 2, nx // 2)``.
    """
    z = np.asarray(z, float)
    valid = _mask(z, mask)
    py, px = _pixel(pixel_um)
    data = np.where(valid, z - z[valid].mean(), 0.0)
    ny, nx = z.shape
    fraction = max(valid.mean(), 1e-12)
    psd = np.abs(np.fft.fft2(data)) ** 2 * (py * px) / (ny * nx) / fraction
    fy = np.fft.fftshift(np.fft.fftfreq(ny, py))
    fx = np.fft.fftshift(np.fft.fftfreq(nx, px))
    return fy, fx, np.fft.fftshift(psd)


# ---------------------------------------------------------------------------------- pipeline
@dataclass
class SurfaceResult:
    """Result of :func:`analyse`: every intermediate surface, the parameters per band and the PSD."""

    height_um: np.ndarray = field(repr=False)
    valid: np.ndarray = field(repr=False)
    filled: np.ndarray = field(repr=False)
    form: Optional[FormFit]
    bands: SurfaceBands = field(repr=False)
    parameters: dict
    psd_freq_per_um: np.ndarray = field(repr=False)
    psd_um4: np.ndarray = field(repr=False)
    settings: dict = field(default_factory=dict)


def analyse(z, pixel_um: Sequence[float], *, mask=None, fill_holes: bool = True, form: Optional[str] = "plane",
            degree: int = 2, s_um: Optional[float] = None, l_um: Optional[float] = None,
            roi: str = "full", roi_radius_fraction: float = 1.0, n_bins: int = 48) -> SurfaceResult:
    """Hole filling → form removal → S / L filter → parameters per band and radial PSD.

    Parameters
    ----------
    z : array_like
        Height map in µm (NaN = invalid).
    pixel_um : sequence of float
        Pixel size ``(y, x)``.
    mask : array_like of bool, optional
        Valid pixels in addition to the finite values.
    fill_holes : bool
        Fill invalid pixels by :func:`fill_holes_laplace` before filtering; filled pixels never enter
        the parameters.
    form : {"plane", "polynomial", "sphere", None}
        Form removed before filtering (None keeps the form).
    degree : int
        Polynomial degree.
    s_um, l_um : float, optional
        Nesting indices of the S and L filter.
    roi : {"full", "circle"}
        Evaluation region; ``"circle"``: centred disc with ``roi_radius_fraction`` of the largest radius.
    n_bins : int
        Radial PSD bins.

    Returns
    -------
    SurfaceResult
        ``parameters`` maps ``"primary"``, ``"waviness"``, ``"roughness"`` to :func:`areal_parameters`.
    """
    from .noise import radial_psd

    z = np.asarray(z, float)
    valid = _mask(z, mask)
    region = valid.copy()
    if roi == "circle":
        region &= circular_roi(z.shape, radius_px=roi_radius_fraction * min(z.shape) / 2.0)
    elif roi != "full":
        raise ValidationError(f"roi must be 'full' or 'circle'; got {roi!r}.")
    if not region.any():
        raise ValidationError("no valid pixel in the evaluation region.")
    if fill_holes:
        filled, _ = fill_holes_laplace(z, valid)
        filter_mask = None
    else:
        filled, filter_mask = np.where(valid, z, np.nan), valid
    fit = None
    if form is not None:
        filled, fit = remove_form(filled, pixel_um, kind=form, degree=degree, mask=region)
    bands = separate(filled, pixel_um, s_um=s_um, l_um=l_um, mask=filter_mask)
    parameters = {name: areal_parameters(values, region & np.isfinite(values))
                  for name, values in (("primary", bands.primary), ("waviness", bands.waviness),
                                       ("roughness", bands.roughness))}
    freq, psd = radial_psd(np.where(region, bands.primary, 0.0), pixel_um, region, n_bins=n_bins,
                           detrend="piston")
    settings = {"fill_holes": fill_holes, "form": form, "degree": degree, "s_um": s_um, "l_um": l_um,
                "roi": roi, "roi_radius_fraction": roi_radius_fraction, "pixel_um": [float(v) for v in pixel_um]}
    return SurfaceResult(z, region, filled, fit, bands, parameters, freq, psd, settings)
