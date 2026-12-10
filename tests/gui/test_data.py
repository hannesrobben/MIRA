"""MIRA GUI data helpers without Qt (MI-91 … MI-99)."""

import numpy as np
import pytest

from mira.gui.data import (RegistrationProfile, blend, class_map, deviation_histogram,
                           difference, load_profile, load_target, polygon_mask, save_profile,
                           save_target, stats_rows)


@pytest.fixture
def report():
    from test_deviation import OPTICS, _product, _target, _truth

    from mira.deviation import compare

    return compare(_product(_truth(1.5), noise=0.01), _target(2.0), optics=OPTICS, sigma=0.01, k=3)


def test_class_map_rows_and_histogram(report):
    classes = class_map(report)
    assert set(np.unique(classes[np.isfinite(classes)])) <= {-1.0, 0.0, 1.0}
    assert (classes == -1).sum() > 0  # structure printed too low
    rows = dict(stats_rows(report))
    assert {"all", "structure", "substrate"} <= set(rows)
    assert rows["all"]["n_valid"] == 3600
    edges, counts = deviation_histogram(report)
    assert counts.sum() == 3600 and len(edges) == len(counts) + 1


def test_target_round_trip(tmp_path):
    from test_deviation import _target

    target = _target(2.0)
    loaded = load_target(save_target(tmp_path / "t.npz", target))
    assert np.array_equal(loaded.values, target.values) and loaded.grid == target.grid
    assert loaded.domain == "height" and loaded.n_structure == target.n_structure


def test_blend_difference_polygon_and_profiles(tmp_path):
    a = np.zeros((8, 8))
    a[2:6, 2:6] = 1
    b = np.roll(a, 1, axis=1)
    rgb = blend(a, b, 0.5)
    assert rgb.shape == (8, 8, 3) and rgb[3, 3].tolist() == [255, 255, 255]  # both bright = white
    assert rgb[3, 2, 1] == 0 and rgb[3, 6, 0] == 0  # only A magenta, only B green
    assert difference(a, b)[3, 6] > 0
    mask = polygon_mask([(1, 1), (1, 6), (6, 6), (6, 1)], (8, 8))
    assert mask[3, 3] and not mask[0, 0]
    with pytest.raises(ValueError):
        polygon_mask([(0, 0), (1, 1)], (4, 4))
    profile = RegistrationProfile("tight", {"whitening": 0.8}, [[1, 1], [1, 5], [5, 5]])
    path = save_profile(tmp_path / "tight.json", profile)
    assert load_profile(path) == profile
    with pytest.raises(FileExistsError):
        save_profile(path, profile)


def _example_with_phase_sign(tmp_path, phase_sign=-1):
    """The NFS example file with ``phase_sign`` in its stored ParameterSet."""
    import json
    import shutil
    from pathlib import Path

    h5py = pytest.importorskip("h5py")
    path = tmp_path / "experiment.h5"
    shutil.copy(Path(__file__).parents[1] / "fixtures" / "nanofactorysystem_dhm_example.h5", path)
    with h5py.File(path, "r+") as f:
        for entry in f["metadata/dhm/parameter_sets"].values():
            ps = json.loads(entry.attrs["parameter_set_json"])
            ps["phase_sign"] = phase_sign
            entry.attrs["parameter_set_json"] = json.dumps(ps)
    return path


def test_layer_context_carries_the_stored_parameter_set(tmp_path):
    from mira.gui.data import layer_context

    context = layer_context(_example_with_phase_sign(tmp_path), "grp-0001")
    assert context["parameter_set"]["phase_sign"] == -1
    assert context["parameter_set"]["parameter_set_id"] == "zeiss63x-insitu-v1"
    assert context["source"] == "mira.gui"
