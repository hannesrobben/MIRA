"""Offline use of nanofactorysystem experiment files (MI-62).

``fixtures/nanofactorysystem_dhm_example.h5`` is a copy of
NanoFactorySystem_automated ``test/storage/data/dhm_example/experiment.h5``
(schema 1.3, commit ``12686ef`` there; layout ``EXPERIMENT_STORAGE.md`` §15):
two service captures with ``ProductSet`` 1.0, one stitched group with its
``GroupSpec`` 1.0 and ``LayerProduct`` 1.0, a legacy capture.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from mira import experiment as ex  # noqa: E402
from mira.deviation import DeviationReport  # noqa: E402
from mira.products import LayerProduct, TileProduct  # noqa: E402
from mira.targets import LayerTarget  # noqa: E402
from mira.utils.exceptions import ValidationError  # noqa: E402

HERE = Path(__file__).parent
EXAMPLE = HERE / "fixtures" / "nanofactorysystem_dhm_example.h5"
PARAMS = {
    "pose_tolerance_um": 1.0,
    "min_confidence": 0.1,
    "min_isotropy": 0.05,
    "min_overlap_px": 2,
}


def _target(product: LayerProduct) -> LayerTarget:
    """A flat target on a 0.1 µm raster covering the product (M6: at least as fine)."""
    header = copy.deepcopy(
        json.loads((HERE / "contracts" / "LayerTarget.example.json").read_text("utf-8"))
    )
    py, px = product.grid.pixel_um
    ny, nx = product.grid.shape
    shape = [int(np.ceil(ny * py / 0.1)), int(np.ceil(nx * px / 0.1))]
    header["grid"] = {
        "origin_um": list(product.grid.origin_um),
        "pixel_um": [0.1, 0.1],
        "shape": shape,
    }
    header["structure_id"] = product.structure_id
    header["layer_index"] = product.layer_index
    for descriptor in header["buffers"]:
        descriptor["shape"] = shape
    return LayerTarget.from_message(
        header, [("height_um", np.zeros(shape, "<f4")), ("mask", np.zeros(shape, "u1"))]
    )


def test_tile_from_the_stored_product_set():
    tile = ex.read_tile(EXAMPLE, "0000")
    assert isinstance(tile, TileProduct)
    assert tile.job_id == "job-100" and tile.grid.shape == (16, 16)
    assert tile.tile_index == 0 and tile.propagation_index == pytest.approx(1.508)


def test_legacy_capture_has_no_tile():
    with pytest.raises(ValidationError, match="no ProductSet"):
        ex.read_tile(EXAMPLE, "0004")


def test_group_info_and_stored_layer():
    info = ex.group_info(EXAMPLE, "grp-0001")
    assert info["members"] == ["0000", "0001"] and info["kind"] == "layer"
    assert info["group_spec"]["message_type"] == "GroupSpec" and info["has_product"]
    layer = ex.read_layer(EXAMPLE, "grp-0001")
    assert isinstance(layer, LayerProduct) and layer.field is not None
    assert layer.member_ids == ("ps-0000", "ps-0001")


def test_rebuild_layer_runs_the_plugin_path_offline():
    stored = ex.read_layer(EXAMPLE, "grp-0001")
    rebuilt = ex.rebuild_layer(EXAMPLE, "grp-0001", PARAMS)
    assert rebuilt.product_id == "grp-0001-offline" and len(rebuilt.tiles) == 2
    assert rebuilt.experiment_uuid == stored.experiment_uuid
    assert rebuilt.config_hash == stored.config_hash and rebuilt.group_id == "grp-0001"
    assert rebuilt.phase_rad.shape == rebuilt.grid.shape and rebuilt.valid.any()


def test_rebuild_needs_the_plugin_parameters_without_defaults():
    with pytest.raises(TypeError):
        ex.rebuild_layer(EXAMPLE, "grp-0001", {"pose_tolerance_um": 1.0})


def test_evaluate_group_and_save_the_report():
    product = ex.read_layer(EXAMPLE, "grp-0001")
    report = ex.evaluate_group(
        EXAMPLE,
        "grp-0001",
        _target(product),
        context={"parameter_set": {"phase_sign": 1}},
        settings={"domain": "phase", "sigma": 0.05},
    )
    assert isinstance(report, DeviationReport)
    header, _ = report.to_message()
    assert (
        header["source"] == "mira.offline"
        and header["product_id"] == product.product_id
    )

    class FakeExperimentFile:  # nanofactorysystem's ExperimentFile.save_result
        def __init__(self):
            self.calls = []

        def save_result(
            self, name, data=None, *, attrs=None, structure=None, capture=None
        ):
            self.calls.append((name, data, attrs, structure, capture))
            return f"/analysis/structures/{structure}/{name}"

    target = FakeExperimentFile()
    path = ex.save_report(
        target, report, name="layer_004_deviation", structure="pillar_03"
    )
    assert path == "/analysis/structures/pillar_03/layer_004_deviation"
    name, data, attrs, structure, _ = target.calls[0]
    assert (
        attrs["message_type"] == "DeviationReport"
        and attrs["header"]["source"] == "mira.offline"
    )
    assert set(data) == {d["name"] for d in header["buffers"]}
    ex.save_layer_product(
        target, product, name="layer_004_offline", structure="pillar_03"
    )
    assert target.calls[1][2]["message_type"] == "LayerProduct"


def test_save_without_the_access_layer_names_it(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "nanofactorysystem", None)
    monkeypatch.setitem(sys.modules, "nanofactorysystem.storage", None)
    product = ex.read_layer(EXAMPLE, "grp-0001")
    with pytest.raises(ImportError, match="nanofactorysystem.storage import"):
        ex.save_layer_product(tmp_path, product, name="x")


def test_save_imports_the_installed_access_layer(tmp_path, monkeypatch):
    """MI-96: a path is opened with nanofactorysystem.storage.ExperimentFile."""
    import sys
    import types

    opened = []

    class ExperimentFile:
        def __init__(self, path):
            opened.append(path)

        def save_result(self, name, data, *, attrs, **where):
            return f"/analysis/{name}"

    package = types.ModuleType("nanofactorysystem")
    storage = types.ModuleType("nanofactorysystem.storage")
    storage.ExperimentFile = ExperimentFile
    package.storage = storage
    monkeypatch.setitem(sys.modules, "nanofactorysystem", package)
    monkeypatch.setitem(sys.modules, "nanofactorysystem.storage", storage)
    monkeypatch.setitem(sys.modules, "experiment_analysis", None)  # old path not used
    product = ex.read_layer(EXAMPLE, "grp-0001")
    path = ex.save_layer_product(tmp_path, product, name="x")
    assert path == "/analysis/x" and opened == [tmp_path]


def test_tile_from_raw_needs_offaxisholo_frames(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "offaxisholo.io.experiment", None)
    with pytest.raises(ImportError, match="OffAxisHolo"):
        ex.tile_from_raw(EXAMPLE, "0004", lambda frames, info: None)


def test_not_an_experiment_file(tmp_path):
    path = tmp_path / "other.h5"
    with h5py.File(path, "w") as f:
        f.attrs["file_type"] = "other"
    with pytest.raises(ValidationError, match="not a nanofactorysystem experiment"):
        ex.group_info(path, "x")


def _hologram(n, phase, carrier):
    y, x = np.indices((n, n), dtype=float)
    reference = np.exp(2j * np.pi * carrier * (x + y) / n)
    return np.abs(np.exp(1j * phase) + reference) ** 2


def test_rebuild_from_raw_frames_with_offaxisholo(tmp_path):
    """Raw archive → OffAxisHolo reconstruction → tiles → offline stitching (needs OffAxisHolo)."""
    pytest.importorskip("offaxisholo.io.experiment")
    from offaxisholo.realtime import (
        DemodConfig,
        DHMConfig,
        RealtimeConfig,
        reconstruct_frames,
    )

    n, carrier = 64, 16
    y, x = np.indices((n, n), dtype=float)
    bump = 1.5 * np.exp(-((x - n / 2) ** 2 + (y - n / 2) ** 2) / (2 * 6.0**2))
    background = [_hologram(n, np.zeros((n, n)), carrier) for _ in range(2)]
    uuid = "6b1f3c1e-2d4a-4f7e-9c0a-1b2c3d4e5f60"
    for capture_id, job_id in (("0000", "job-100"), ("0001", "job-101")):
        path = tmp_path / uuid / "captures" / f"{capture_id}_{job_id}.h5"
        path.parent.mkdir(parents=True, exist_ok=True)
        frames = np.stack([_hologram(n, bump, carrier) for _ in range(2)]).astype(
            np.float32
        )
        records = [
            {"index": i, "used": True, "reject_reason": None, "metrics": {}}
            for i in range(2)
        ]
        with h5py.File(path, "w") as f:
            f.attrs.update(
                {
                    "file_type": "dhmconnect.raw_capture",
                    "schema_version": "1.0",
                    "frame_records_json": json.dumps(records),
                    "context_json": "{}",
                    "request_json": "{}",
                }
            )
            f.create_dataset("frames", data=frames)
            f.create_dataset("frame_index", data=np.arange(2, dtype=np.int32))
            f.create_dataset("camera_time_s", data=np.full(2, np.nan))
    config = RealtimeConfig(
        dhm=DHMConfig(
            wavelength_m=0.674994e-6,
            pixel_pitch_m=(0.1738e-6 / 2, 0.1738e-6 / 2),
            dc_radius=4,
        ),
        demod=DemodConfig(size=n, order=(-carrier, -carrier), crop=32, radius=8),
    )

    def reconstruct(frames, info):
        return reconstruct_frames(list(frames), background, config)

    tiles = [
        ex.tile_from_raw(EXAMPLE, c, reconstruct, raw_root=tmp_path, verify=False)
        for c in ("0000", "0001")
    ]
    assert tiles[0].product_id == "raw-0000" and tiles[0].tile_index == 0
    layer = ex.rebuild_layer(EXAMPLE, "grp-0001", PARAMS, tiles=tiles)
    assert len(layer.tiles) == 2 and layer.valid.any()
