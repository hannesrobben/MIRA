"""Data sources and presentation helpers of the MIRA GUI (no Qt; MI-91, MI-92, MI-93, MI-99).

Only reading, picking and arranging; every number comes from the ``mira`` core
(``evaluate_layer``, ``register_pair``, ``fit_control_points``). Files are read without pickle.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["list_layer_groups", "load_layer", "layer_context", "save_target", "load_target", "load_height_map",
           "class_map",
           "stats_rows", "deviation_histogram", "blend", "difference", "polygon_mask",
           "RegistrationProfile", "save_profile", "load_profile"]


# ---------------------------------------------------------------------------------- sources
def list_layer_groups(path: str | Path) -> list[dict]:
    """Groups of an experiment file (``/dhm_groups``) with id, structure, layer and product flag."""
    from ..experiment import open_experiment

    rows = []
    with open_experiment(path) as f:
        groups = f.get("dhm_groups")
        if groups is None:
            return []
        for group_id in sorted(groups):
            group = groups[group_id]
            attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in group.attrs.items()}
            rows.append({"group_id": group_id, "structure": attrs.get("structure", ""),
                         "layer_id": attrs.get("layer_id", attrs.get("layer_index", "")),
                         "has_product": "product" in group})
    return rows


def load_layer(path: str | Path, group_id: str):
    """The stored ``LayerProduct`` of a group."""
    from ..experiment import read_layer

    return read_layer(path, group_id)


def layer_context(path: str | Path, group_id: str) -> dict:
    """The ``evaluate_layer`` context of a group: the ParameterSet its captures were computed with.

    The member captures name their ParameterSet by ``config_hash``; the file stores it under
    ``/metadata/dhm/parameter_sets/<config_hash>``. ``phase_sign`` and the optics come from there.

    Parameters
    ----------
    path : str or Path
        ``experiment.h5`` or its folder.
    group_id : str

    Returns
    -------
    dict
        ``{"source": "mira.gui", "parameter_set": {...}}``, or only ``source`` if the members
        name no stored ParameterSet or different ones (then nothing is guessed).
    """
    from ..experiment import open_experiment

    context: dict = {"source": "mira.gui"}
    with open_experiment(path) as f:
        group = f[f"dhm_groups/{group_id}"]
        index = f.get("capture_index")
        stored = f.get("metadata/dhm/parameter_sets")
        if index is None or stored is None:
            return context
        hashes = set()
        for member in group["members"][()]:
            capture_id = member.decode() if isinstance(member, bytes) else str(member)
            if capture_id not in index.attrs:
                continue
            target = index.attrs[capture_id]
            capture = f[target.decode() if isinstance(target, bytes) else target]
            value = capture.attrs.get("config_hash", "")
            value = value.decode() if isinstance(value, bytes) else str(value)
            if value:
                hashes.add(value)
        if len(hashes) == 1 and next(iter(hashes)) in stored:
            raw = stored[next(iter(hashes))].attrs.get("parameter_set_json", "")
            raw = raw.decode() if isinstance(raw, bytes) else str(raw)
            if raw:
                context["parameter_set"] = json.loads(raw)
    return context


def save_target(path: str | Path, target) -> Path:
    """Write a ``LayerTarget`` as ``.npz`` (header JSON + named buffers, no pickle)."""
    header, buffers = target.to_message()
    arrays = {f"buffer_{name}": np.asarray(array) for name, array in buffers}
    np.savez(path, header_json=np.array(json.dumps(header)), **arrays)
    return Path(path)


def load_target(path: str | Path):
    """Read a ``LayerTarget`` written by :func:`save_target`."""
    from ..targets import LayerTarget

    with np.load(path, allow_pickle=False) as data:
        header = json.loads(str(data["header_json"]))
        names = [d["name"] for d in header.get("buffers", [])]
        buffers = [np.asarray(data[f"buffer_{n}"]) for n in names]
    return LayerTarget.from_message(header, buffers)


def load_height_map(path: str | Path) -> tuple[np.ndarray, tuple[float, float], str]:
    """Read a height map for the surface panel (MI-94): ``(height_um, pixel_um (y, x), source)``.

    ``.npz`` with ``height_um`` and ``pixel_um`` (e.g. an export of a converted layer, or of the
    confocal software converted to µm), read without pickle.

    Raises
    ------
    ValueError
        If a key is missing; heights must be given in µm with the pixel size (no guessing).
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        missing = {"height_um", "pixel_um"} - set(data.files)
        if missing:
            raise ValueError(f"{path.name}: missing {sorted(missing)}; a height map needs "
                             "'height_um' (µm) and 'pixel_um' (y, x in µm)")
        height = np.asarray(data["height_um"], dtype=float)
        pixel = tuple(float(v) for v in np.atleast_1d(data["pixel_um"]))
    if len(pixel) == 1:
        pixel = (pixel[0], pixel[0])
    return height, pixel, str(path)


# --------------------------------------------------------------------------- deviation view
def class_map(report) -> np.ndarray:
    """Classes of the deviation: −1 too low (< −k·σ), 0 inside, +1 too high, NaN invalid.

    ``σ`` and ``k`` are those of ``report.stats["classification"]`` (the comparison's own values).
    """
    classification = dict(report.stats.get("classification") or {})
    sigma, k = classification.get("sigma"), classification.get("k", 3.0)
    deviation = np.asarray(report.deviation, dtype=float)
    out = np.zeros(deviation.shape, dtype=float)
    if sigma:
        out[deviation < -k * sigma] = -1.0
        out[deviation > k * sigma] = 1.0
    out[~np.asarray(report.valid, dtype=bool)] = np.nan
    return out


def stats_rows(report) -> list[tuple[str, dict]]:
    """``[("all", stats), ("structure", stats), …]`` for the statistics table."""
    stats = dict(report.stats)
    keys = ("rmse", "mae", "sigma", "mean", "n_valid")
    rows = [("all", {k: stats.get(k) for k in keys})]
    for name, values in dict(stats.get("segments") or {}).items():
        rows.append((str(name), {k: dict(values).get(k) for k in keys}))
    return rows


def deviation_histogram(report, bins: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Histogram ``(edges, counts)`` of the valid deviation values."""
    values = np.asarray(report.deviation, dtype=float)[np.asarray(report.valid, dtype=bool)]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.array([0.0, 1.0]), np.array([0])
    counts, edges = np.histogram(values, bins=bins)
    return edges, counts


# ------------------------------------------------------------------------ registration view
def _normalised(image: np.ndarray) -> np.ndarray:
    data = np.asarray(image, dtype=float)
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return np.zeros_like(data)
    lo, hi = np.percentile(finite, [1, 99])
    return np.clip((data - lo) / (hi - lo if hi > lo else 1.0), 0.0, 1.0)


def blend(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """Magenta / green overlay of two equally shaped images (white = both bright), RGB uint8.

    ``alpha`` weights B (0 = only A, 1 = only B, 0.5 = both); template: the colleague's overlay.
    """
    na, nb = _normalised(a), _normalised(b)
    wa, wb = 1.0 - float(alpha), float(alpha)
    rgb = np.stack([na * wa * 2, nb * wb * 2, na * wa * 2], axis=-1)
    return np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``b − a`` of the normalised images (shown with a symmetric colour map)."""
    return _normalised(b) - _normalised(a)


def polygon_mask(points_yx: Sequence[Sequence[float]], shape: tuple[int, int]) -> np.ndarray:
    """Boolean mask of the polygon through ``points_yx`` (pixel coordinates; MI-99 fallback)."""
    from skimage.draw import polygon

    points = np.asarray(points_yx, dtype=float)
    if points.shape[0] < 3:
        raise ValueError("a polygon needs at least three points")
    rows, cols = polygon(points[:, 0], points[:, 1], shape=shape)
    mask = np.zeros(shape, dtype=bool)
    mask[rows, cols] = True
    return mask


@dataclass
class RegistrationProfile:
    """A saved manual registration setting (MI-99): name, settings mapping, optional polygon."""

    name: str
    settings: dict
    polygon_yx_px: list = field(default_factory=list)
    note: str = ""

    def to_json(self) -> dict:
        """JSON form."""
        return {"name": self.name, "settings": self.settings, "polygon_yx_px": self.polygon_yx_px,
                "note": self.note, "kind": "mira.registration_profile", "version": 1}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "RegistrationProfile":
        """Read :meth:`to_json`."""
        if data.get("kind") != "mira.registration_profile":
            raise ValueError("not a MIRA registration profile")
        return cls(str(data["name"]), dict(data["settings"]), list(data.get("polygon_yx_px", [])),
                   str(data.get("note", "")))


def save_profile(path: str | Path, profile: RegistrationProfile) -> Path:
    """Write a profile (refuses to overwrite)."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; choose another name")
    path.write_text(json.dumps(profile.to_json(), indent=2), encoding="utf-8")
    return path


def load_profile(path: str | Path) -> RegistrationProfile:
    """Read a profile."""
    return RegistrationProfile.from_json(json.loads(Path(path).read_text(encoding="utf-8")))
