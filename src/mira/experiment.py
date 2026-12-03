"""Offline use of nanofactorysystem experiment files (MI-62).

Fusion, stitching and comparison run on the products stored in
``experiment.h5`` (layout ``EXPERIMENT_STORAGE.md`` §15 of
NanoFactorySystem_automated, schema 1.3) and, through OffAxisHolo, on the raw
frames of the DHMConnect raw archive:

* :func:`read_tile` rebuilds the :class:`~mira.products.TileProduct` of a
  capture from its stored ``ProductSet`` (``header_json`` + buffers);
* :func:`read_layer` reads the stitched ``LayerProduct`` of a group;
* :func:`rebuild_layer` reruns fusion / stitching of a group offline with the
  same plug-in path as the DHM service (stored ``GroupSpec`` →
  :class:`~mira.plugins.dhmconnect.GroupSession`), e.g. with other parameters;
* :func:`tile_from_raw` reconstructs a tile from its raw frames (file or raw
  archive) with a reconstruction function the caller provides (OffAxisHolo);
* :func:`evaluate_group` compares a group's layer with its target
  (:func:`mira.api.evaluate_layer`);
* :func:`save_report` / :func:`save_layer_product` write results under
  ``/analysis`` through nanofactorysystem's access layer ``ExperimentFile``
  (optional; only that layer writes the file).

Only ``h5py`` is used to read (imported on first use, extra ``io``), always
with HDF5 file locking off; nanofactorysystem and OffAxisHolo are optional.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .api import evaluate_layer
from .deviation import DeviationReport
from .plugins.dhmconnect import GroupSession, PluginParameters
from .products import LayerProduct, TileProduct
from .targets import LayerTarget
from .utils.exceptions import ValidationError

__all__ = [
    "evaluate_group",
    "group_info",
    "open_experiment",
    "read_layer",
    "read_tile",
    "rebuild_layer",
    "save_layer_product",
    "save_report",
    "tile_from_raw",
]

EXPERIMENT_FILE_TYPE = "nanofactory.experiment"


def _h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Reading experiment files needs h5py (pip install mira[io])."
        ) from exc
    return h5py


def _text(value: Any) -> Any:
    if isinstance(value, bytes | np.bytes_):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


def open_experiment(path: str | Path):
    """Open ``experiment.h5`` (file or folder) read-only without file locking.

    Raises
    ------
    ValidationError
        If the file is not a nanofactorysystem experiment file of schema 1.x.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "experiment.h5"
    f = _h5py().File(path, "r", locking=False)
    if _text(f.attrs.get("file_type")) != EXPERIMENT_FILE_TYPE or not str(
        _text(f.attrs.get("schema_version", ""))
    ).startswith("1."):
        f.close()
        raise ValidationError(
            f"{path} is not a nanofactorysystem experiment file (1.x)."
        )
    return f


def _capture_group(f, capture_id: str):
    index = f.get("capture_index")
    if index is None or capture_id not in index.attrs:
        raise ValidationError(f"No capture {capture_id!r} in the experiment file.")
    return f[_text(index.attrs[capture_id])]


def read_tile(path: str | Path, capture_id: str) -> TileProduct:
    """The tile product of a capture from its stored ``ProductSet``.

    Parameters
    ----------
    path : str or Path
        ``experiment.h5`` or its folder.
    capture_id : str

    Returns
    -------
    TileProduct

    Raises
    ------
    ValidationError
        If the capture holds no service ``ProductSet``.
    """
    with open_experiment(path) as f:
        products = _capture_group(f, capture_id).get("products")
        if products is None or "header_json" not in products.attrs:
            raise ValidationError(
                f"Capture {capture_id} holds no ProductSet (no service result)."
            )
        header = json.loads(_text(products.attrs["header_json"]))
        descriptors = (header.get("reconstruction") or {}).get("buffers", [])
        buffers = [
            (d["name"], np.asarray(products[d["name"]][()])) for d in descriptors
        ]
    return TileProduct.from_message(header, buffers)


def group_info(path: str | Path, group_id: str) -> dict:
    """Attributes of a group (``/dhm_groups/<id>``) with its ``GroupSpec`` and member capture ids."""
    with open_experiment(path) as f:
        group = f[f"dhm_groups/{group_id}"]
        info = {}
        for name, value in group.attrs.items():
            value = _text(value)
            if name.endswith("_json"):
                info[name[:-5]] = json.loads(value) if value else {}
            else:
                info[name] = value
        info["members"] = [_text(m) for m in group["members"][()]]
        info["has_product"] = "product" in group
        return info


def read_layer(path: str | Path, group_id: str) -> LayerProduct:
    """The stored ``LayerProduct`` of a group (:meth:`LayerProduct.from_h5`)."""
    with open_experiment(path) as f:
        return LayerProduct.from_h5(f[f"dhm_groups/{group_id}/product"])


_SERVICE_IDS = (
    "experiment_uuid",
    "context_id",
    "job_id",
    "parameter_set_id",
    "config_hash",
)


def rebuild_layer(
    path: str | Path,
    group_id: str,
    params: PluginParameters | Mapping[str, Any],
    *,
    tiles: Sequence[TileProduct] | None = None,
    product_id: str | None = None,
) -> LayerProduct:
    """Rerun fusion / stitching of a stored group offline.

    The stored ``GroupSpec`` and the member tiles go through the same
    :class:`~mira.plugins.dhmconnect.GroupSession` as in the DHM service, so
    the result can be compared with the stored ``LayerProduct`` or recomputed
    with other parameters.

    Parameters
    ----------
    path : str or Path
    group_id : str
    params : PluginParameters or mapping
        Plug-in parameters (``pose_tolerance_um``, ``min_confidence``,
        ``min_isotropy`` have no defaults, M7).
    tiles : sequence of TileProduct, optional
        Member tiles in position order; default the stored ``ProductSet`` of
        every member capture (:func:`read_tile`). Pass tiles from
        :func:`tile_from_raw` to rebuild from the raw frames.
    product_id : str, optional
        Id of the new product; default ``"<group_id>-offline"``.

    Returns
    -------
    LayerProduct
    """
    info = group_info(path, group_id)
    spec = info.get("group_spec") or {}
    if spec.get("message_type") != "GroupSpec":
        raise ValidationError(f"Group {group_id} stores no GroupSpec.")
    if tiles is None:
        tiles = [read_tile(path, capture_id) for capture_id in info["members"]]
    if not tiles:
        raise ValidationError(f"Group {group_id} has no member tiles.")
    first = tiles[0]
    metadata = {key: getattr(first, key, None) for key in _SERVICE_IDS}
    metadata["experiment_uuid"] = (first.capture or {}).get("experiment_uuid")
    if info.get("has_product"):
        stored = read_layer(path, group_id)
        metadata.update({key: getattr(stored, key) for key in _SERVICE_IDS})
    # n_surround comes from the tiles' capture context (MosaicBuilder.close)
    metadata = {k: v for k, v in metadata.items() if v is not None}
    session = GroupSession(
        spec,
        params,
        tile_shape=first.grid.shape,
        pixel_um=first.grid.pixel_um,
        group_id=group_id,
        product_id=product_id or f"{group_id}-offline",
        metadata=metadata,
    )
    for tile in tiles:
        session.add_tile(tile)
    return session.close()


def tile_from_raw(
    path: str | Path,
    capture_id: str,
    reconstruct: Callable[[np.ndarray, list], Any],
    *,
    raw_root: str | Path | None = None,
    verify: bool = True,
) -> TileProduct:
    """Reconstruct a tile from its raw frames (experiment file or raw archive).

    Parameters
    ----------
    path : str or Path
    capture_id : str
    reconstruct : callable
        ``reconstruct(frames, frame_info) -> ReconstructionResult`` (OffAxisHolo
        ``reconstruct_frames`` with the background and configuration bound).
    raw_root : str or Path, optional
        Local copy of the DHMConnect archive root (see
        ``offaxisholo.io.experiment.resolve_raw_path``).
    verify : bool, optional
        Check the SHA-256 of an archive file against ``raw_ref``.

    Returns
    -------
    TileProduct
        With the capture context of the stored ``ProductSet`` (or of the
        capture's ``context_json``) and the id ``"raw-<capture_id>"``.

    Raises
    ------
    ImportError
        Without OffAxisHolo (the frames are read by ``offaxisholo.io.experiment``).
    """
    try:
        from offaxisholo.io.experiment import capture_frames
    except ImportError as exc:
        raise ImportError(
            "tile_from_raw needs OffAxisHolo (offaxisholo.io.experiment, K12)."
        ) from exc
    frames, info = capture_frames(path, capture_id, raw_root=raw_root, verify=verify)
    with open_experiment(path) as f:
        group = _capture_group(f, capture_id)
        products = group.get("products")
        capture = None
        job_id = _text(group.attrs.get("job_id", "")) or None
        if products is not None and "header_json" in products.attrs:
            capture = json.loads(_text(products.attrs["header_json"])).get("capture")
        if capture is None:
            capture = json.loads(_text(group.attrs.get("context_json", "{}")) or "{}")
    result = reconstruct(frames, info)
    return TileProduct.from_reconstruction(
        result, capture, product_id=f"raw-{capture_id}", job_id=job_id
    )


def evaluate_group(
    path: str | Path,
    group_id: str,
    target: LayerTarget,
    *,
    product: LayerProduct | None = None,
    context: Mapping[str, Any] | None = None,
    settings: Mapping[str, Any] | None = None,
) -> DeviationReport:
    """Compare a group's layer with its target (:func:`mira.api.evaluate_layer`).

    Parameters
    ----------
    path : str or Path
    group_id : str
    target : LayerTarget
    product : LayerProduct, optional
        Default the stored product (:func:`read_layer`); pass the result of
        :func:`rebuild_layer` to compare a recomputed layer.
    context, settings : mapping, optional
        Passed to :func:`mira.api.evaluate_layer`; ``source`` defaults to
        ``"mira.offline"``.
    """
    product = product if product is not None else read_layer(path, group_id)
    context = {"source": "mira.offline", **dict(context or {})}
    return evaluate_layer(product, target, context=context, settings=settings)


def _experiment_file(experiment):
    if hasattr(experiment, "save_result"):
        return experiment
    try:
        from nanofactorysystem.storage import ExperimentFile
    except ImportError as exc:
        raise ImportError(
            "Writing results needs nanofactorysystem's access layer "
            "(from nanofactorysystem.storage import ExperimentFile; install "
            "nanofactorysystem) or an ExperimentFile object."
        ) from exc
    return ExperimentFile(experiment)


def _save_message(experiment, name: str, header: dict, buffers, **where) -> str:
    data = {buffer_name: np.asarray(array) for buffer_name, array in buffers}
    attrs = {
        "message_type": header.get("message_type", ""),
        "header": header,
        "producer": "mira",
    }
    return _experiment_file(experiment).save_result(name, data, attrs=attrs, **where)


def save_report(
    experiment,
    report: DeviationReport,
    *,
    name: str,
    structure: str | None = None,
    capture: str | None = None,
) -> str:
    """Store a ``DeviationReport`` under ``/analysis`` through ``ExperimentFile.save_result``.

    Parameters
    ----------
    experiment : ExperimentFile or path
        nanofactorysystem's access object, or the experiment path (then
        ``nanofactorysystem.storage.ExperimentFile`` must be importable).
    report : DeviationReport
    name : str
        Result name, e.g. ``"layer_004_deviation"``.
    structure, capture : str, optional
        Structure or capture the result belongs to.

    Returns
    -------
    str
        HDF5 path of the result (``/analysis/...``); the header is the
        attribute ``header_json``, every buffer a dataset.
    """
    header, buffers = report.to_message()
    return _save_message(
        experiment, name, header, buffers, structure=structure, capture=capture
    )


def save_layer_product(
    experiment,
    product: LayerProduct,
    *,
    name: str,
    structure: str | None = None,
) -> str:
    """Store a recomputed ``LayerProduct`` under ``/analysis`` (see :func:`save_report`)."""
    header, buffers = product.to_message()
    return _save_message(experiment, name, header, buffers, structure=structure)
