"""Typed fronts of the GUI-facing settings mappings (MI-98).

The mappings stay the stored and passed form (``evaluate_layer(settings=…)``, keyword arguments
of ``register_pair``); these dataclasses give them units, ranges and help texts for forms
(``nfqt.forms.ParamForm``) and validate them. Round trip is exact: ``from_mapping(m).to_mapping()
== m`` for every valid mapping; keys a front does not know are kept in ``extra`` and written back
(``evaluate_layer`` still refuses them, so nothing changes in behaviour).

No defaults are invented: values the API leaves to the caller (tolerances of M7) are ``None``
(= not set) here as well.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any

from .ui_meta import ui_field
from .utils.exceptions import ValidationError

__all__ = ["EvaluationSettings", "RegistrationSettings", "SurfaceSettings"]

_DOMAINS = (None, "phase", "height")
_SIGNALS = ("field", "phase", "intensity")


def _from_mapping(cls, mapping: Mapping[str, Any], renames: Mapping[str, str] = {}):
    data = dict(mapping or {})
    names = {f.name for f in fields(cls)} - {"extra"}
    values = {}
    for name in names:
        key = renames.get(name, name)
        if key in data:
            values[name] = data.pop(key)
    return cls(**values, extra=data)


def _to_mapping(obj, renames: Mapping[str, str] = {}) -> dict:
    out = {}
    for f in fields(obj):
        if f.name == "extra":
            continue
        value = getattr(obj, f.name)
        if value is not None:
            out[renames.get(f.name, f.name)] = value
    out.update(obj.extra)
    return out


@dataclass
class EvaluationSettings:
    """Settings of :func:`mira.api.evaluate_layer` (keys of ``SETTINGS_KEYS``).

    ``segments`` (a label image) is not a form value; it travels in ``extra``.
    """

    domain: str | None = ui_field(None, label="Domain", choices=_DOMAINS, section="Comparison",
                                  help="'phase', 'height' or empty = automatic (M5 / OM4).")
    sigma: float | None = ui_field(None, label="Noise level σ", min=0.0, decimals=6,
                                   section="Comparison",
                                   help="Noise in the unit of the domain (rad or µm); empty = "
                                        "estimated by the comparison.")
    k: float | None = ui_field(None, label="Class width k (±k·σ)", min=0.0, step=0.5,
                               decimals=2, section="Comparison",
                               help="Deviation classes ±k·σ; empty = 3 (evaluate_layer default).")
    shift_um: tuple[float, float] | None = ui_field(None, label="Pose shift (y, x)", unit="µm",
                                                    section="Registration",
                                                    help="Shift of the target relative to the "
                                                         "product.")
    min_coverage: float | None = ui_field(None, label="Minimum coverage", min=0.0, max=1.0,
                                          step=0.05, decimals=3, section="Comparison",
                                          help="Fraction of valid target pixels; empty = 0.9.")
    extra: dict = field(default_factory=dict)

    def validate(self) -> "EvaluationSettings":
        """Raise ``ValidationError`` for values ``evaluate_layer`` would refuse."""
        if self.domain not in _DOMAINS:
            raise ValidationError(f"domain must be one of {_DOMAINS}, not {self.domain!r}")
        if self.sigma is not None and self.sigma < 0:
            raise ValidationError("sigma must not be negative")
        if self.k is not None and self.k <= 0:
            raise ValidationError("k must be positive")
        if self.min_coverage is not None and not 0 <= self.min_coverage <= 1:
            raise ValidationError("min_coverage must lie in [0, 1]")
        if self.shift_um is not None and len(self.shift_um) != 2:
            raise ValidationError("shift_um needs two values (y, x)")
        return self

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any] | None) -> "EvaluationSettings":
        """Front of a ``settings`` mapping (unknown keys and ``segments`` kept in ``extra``)."""
        settings = _from_mapping(cls, mapping or {})
        if settings.shift_um is not None:
            settings.shift_um = tuple(float(v) for v in settings.shift_um)
        return settings

    def to_mapping(self) -> dict:
        """The ``settings`` mapping (unset values omitted, ``extra`` written back)."""
        return _to_mapping(self)


@dataclass
class RegistrationSettings:
    """Keyword arguments of :func:`mira.register.register_pair`.

    ``pose_tolerance_um``, ``min_confidence`` and ``min_isotropy`` have no default in the API
    (acceptance tolerances wait for M7); they are ``None`` = not set until the user gives them.
    """

    pose_tolerance_um: float | None = ui_field(None, label="Pose tolerance", unit="µm", min=0.0,
                                               decimals=3, section="Search",
                                               help="Search radius around the stage prior.")
    min_confidence: float | None = ui_field(None, label="Minimum confidence", min=0.0, max=1.0,
                                            decimals=3, section="Acceptance",
                                            help="Below it the stage position is kept and the "
                                                 "tile flagged (no default, M7).")
    min_isotropy: float | None = ui_field(None, label="Minimum isotropy", min=0.0, max=1.0,
                                          decimals=3, section="Acceptance",
                                          help="Below it the shift is projected on the "
                                               "determined direction (no default, M7).")
    min_overlap_px: int = ui_field(16, label="Minimum overlap", unit="px", min=1,
                                   section="Search")
    upsample_factor: int = ui_field(20, label="Sub-pixel upsampling", min=1, max=1000,
                                    section="Search", advanced=True)
    signal: str = ui_field("field", label="Signal", choices=_SIGNALS, section="Search")
    sidelobe_margin_px: int = ui_field(4, label="Side-lobe margin", unit="px", min=0,
                                       section="Confidence", advanced=True)
    peak_exclusion_px: float = ui_field(2.0, label="Peak exclusion", unit="px", min=0.0,
                                        decimals=2, section="Confidence", advanced=True)
    whitening: float = ui_field(0.5, label="Spectral whitening", min=0.0, max=1.0, decimals=2,
                                section="Filter")
    lowpass_sigma_px: float = ui_field(1.0, label="Low-pass σ", unit="px", min=0.0, decimals=2,
                                       section="Filter")
    confidence_lowpass_px: float = ui_field(1.5, label="Confidence low-pass", unit="px", min=0.0,
                                            decimals=2, section="Confidence", advanced=True)
    iterations: int = ui_field(2, label="Iterations", min=1, max=10, section="Search")
    extra: dict = field(default_factory=dict)

    def validate(self) -> "RegistrationSettings":
        """Raise ``ValidationError`` for invalid values."""
        if self.signal not in _SIGNALS:
            raise ValidationError(f"signal must be one of {_SIGNALS}")
        for name in ("min_confidence", "min_isotropy"):
            value = getattr(self, name)
            if value is not None and not 0 <= value <= 1:
                raise ValidationError(f"{name} must lie in [0, 1]")
        if self.pose_tolerance_um is not None and self.pose_tolerance_um < 0:
            raise ValidationError("pose_tolerance_um must not be negative")
        return self

    def missing(self) -> list[str]:
        """Required values that are not set (``register_pair`` has no default for them)."""
        return [n for n in ("pose_tolerance_um", "min_confidence", "min_isotropy")
                if getattr(self, n) is None]

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any] | None) -> "RegistrationSettings":
        """Front of a keyword mapping (unknown keys kept in ``extra``)."""
        return _from_mapping(cls, mapping or {})

    def to_mapping(self) -> dict:
        """Keyword arguments for ``register_pair`` (unset required values omitted)."""
        return _to_mapping(self)


_FORMS = (None, "plane", "polynomial", "sphere")
_ROIS = ("full", "circle")


@dataclass
class SurfaceSettings:
    """Settings of :func:`mira.surface.analyse` (MI-94): keyword arguments with units and ranges."""

    fill_holes: bool = ui_field(True, label="Fill holes (Laplace)", section="Preparation",
                                help="Fill invalid pixels before filtering; filled pixels never "
                                     "enter the parameters.")
    form: str | None = ui_field("plane", label="Form removal", choices=_FORMS, section="Preparation",
                                help="Least-squares form removed before filtering; empty = keep.")
    degree: int = ui_field(2, label="Polynomial degree", min=1, max=6, section="Preparation",
                           help="Total degree for form 'polynomial'.")
    s_um: float | None = ui_field(None, label="S filter λs", unit="µm", min=0.0, decimals=3,
                                  section="Filter", help="ISO 16610-61 nesting index of the S "
                                                         "filter (removes small scales); empty = off.")
    l_um: float | None = ui_field(None, label="L filter λc", unit="µm", min=0.0, decimals=3,
                                  section="Filter", help="ISO 16610-61 nesting index of the L "
                                                         "filter (waviness / roughness); empty = off.")
    roi: str = ui_field("full", label="Region", choices=_ROIS, section="Region",
                        help="'circle' = centred disc instead of the whole map.")
    roi_radius_fraction: float = ui_field(1.0, label="Disc radius", min=0.05, max=1.0, step=0.05,
                                          decimals=2, section="Region",
                                          help="Fraction of the largest centred disc.")
    extra: dict = field(default_factory=dict)

    def validate(self) -> "SurfaceSettings":
        """Raise ``ValidationError`` for values ``analyse`` would refuse."""
        if self.form not in _FORMS:
            raise ValidationError(f"form must be one of {_FORMS}, not {self.form!r}")
        if self.roi not in _ROIS:
            raise ValidationError(f"roi must be one of {_ROIS}, not {self.roi!r}")
        for name in ("s_um", "l_um"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValidationError(f"{name} must be positive")
        if self.s_um is not None and self.l_um is not None and self.s_um >= self.l_um:
            raise ValidationError("λs must be smaller than λc")
        if not 0 < self.roi_radius_fraction <= 1:
            raise ValidationError("roi_radius_fraction must lie in (0, 1]")
        if self.degree < 1:
            raise ValidationError("degree must be at least 1")
        return self

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any] | None) -> "SurfaceSettings":
        """Front of a keyword mapping of ``analyse`` (unknown keys kept in ``extra``)."""
        return _from_mapping(cls, mapping or {})

    def to_mapping(self) -> dict:
        """Keyword arguments of ``analyse`` (unset values omitted, ``extra`` written back)."""
        out = _to_mapping(self)
        if self.form is None:
            out["form"] = None  # None is a real choice here (keep the form), not "not set"
        return out
