"""UI metadata and typed settings fronts (MI-98)."""

import dataclasses
import importlib

import pytest

from mira.settings import EvaluationSettings, RegistrationSettings, SurfaceSettings
from mira.ui_meta import COUNT_UNITS, UI_KEYS, UNIT_SUFFIXES, field_ui, ui, ui_field
from mira.utils.exceptions import ValidationError

FRONTS = (EvaluationSettings, RegistrationSettings, SurfaceSettings)


def test_ui_checks_keys_and_units():
    with pytest.raises(KeyError):
        ui(colour="red")
    with pytest.raises(ValueError):
        ui(unit="inch")
    assert ui(label="A", unit="µm", min=None) == {"label": "A", "unit": "µm"}


@pytest.mark.parametrize("cls", FRONTS)
def test_unit_suffixes_and_ranges(cls):
    for name, meta in field_ui(cls).items():
        unit = meta.get("unit")
        if unit in UNIT_SUFFIXES:
            assert name.endswith(UNIT_SUFFIXES[unit]), name
        elif unit is not None:
            assert unit in COUNT_UNITS
        if "min" in meta and "max" in meta:
            assert meta["min"] <= meta["max"]


@pytest.mark.parametrize("package", ["offaxisholo.ui_meta", "nanofactorysystem.ui_meta"])
def test_keys_identical_to_the_other_libraries(package):
    other = pytest.importorskip(package)
    assert tuple(other.UI_KEYS) == UI_KEYS
    if hasattr(other, "UNIT_SUFFIXES"):
        assert dict(other.UNIT_SUFFIXES).items() >= {k: v for k, v in UNIT_SUFFIXES.items()
                                                     if k in other.UNIT_SUFFIXES}.items()


def test_evaluation_settings_round_trip_and_validation():
    segments = object()
    mapping = {"domain": "height", "sigma": 0.02, "k": 2.5, "shift_um": (0.5, -1.0),
               "min_coverage": 0.8, "segments": segments}
    settings = EvaluationSettings.from_mapping(mapping)
    assert settings.extra == {"segments": segments}
    assert settings.to_mapping() == mapping
    assert EvaluationSettings.from_mapping({}).to_mapping() == {}
    assert EvaluationSettings.from_mapping({"unknown": 1}).to_mapping() == {"unknown": 1}
    for bad in ({"domain": "volume"}, {"k": 0}, {"min_coverage": 1.5}, {"sigma": -1}):
        with pytest.raises(ValidationError):
            EvaluationSettings.from_mapping(bad).validate()


def test_evaluation_settings_drive_evaluate_layer():
    from mira.api import SETTINGS_KEYS

    names = {f.name for f in dataclasses.fields(EvaluationSettings)} - {"extra"}
    assert names | {"segments"} == set(SETTINGS_KEYS)


def test_registration_settings_match_register_pair():
    import inspect

    from mira.register import register_pair

    params = inspect.signature(register_pair).parameters
    front = RegistrationSettings()
    for f in dataclasses.fields(RegistrationSettings):
        if f.name == "extra":
            continue
        assert f.name in params
        default = params[f.name].default
        if default is not inspect.Parameter.empty:
            assert getattr(front, f.name) == default, f.name
    assert front.missing() == ["pose_tolerance_um", "min_confidence", "min_isotropy"]
    full = RegistrationSettings.from_mapping({"pose_tolerance_um": 2.0, "min_confidence": 0.3,
                                              "min_isotropy": 0.2, "upsample_factor": 50})
    assert full.missing() == [] and full.to_mapping()["upsample_factor"] == 50
    with pytest.raises(ValidationError):
        RegistrationSettings(signal="noise").validate()


def test_new_setting_needs_only_a_field():
    @dataclasses.dataclass
    class Extended(EvaluationSettings):
        smoothing_um: float | None = ui_field(None, label="Smoothing", unit="µm")

    assert field_ui(Extended)["smoothing_um"]["unit"] == "µm"
    assert Extended.from_mapping({"smoothing_um": 1.0}).to_mapping() == {"smoothing_um": 1.0}


def test_surface_settings_round_trip_and_validation():
    mapping = {"fill_holes": False, "form": None, "degree": 3, "s_um": 0.8, "l_um": 25.0,
               "roi": "circle", "roi_radius_fraction": 0.9}
    settings = SurfaceSettings.from_mapping(mapping).validate()
    assert settings.to_mapping() == mapping
    for bad in ({"s_um": 5.0, "l_um": 2.0}, {"roi": "square"}, {"form": "cone"}, {"l_um": -1.0},
                {"roi_radius_fraction": 0.0}):
        with pytest.raises(ValidationError):
            SurfaceSettings.from_mapping(bad).validate()
