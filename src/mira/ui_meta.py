"""Form metadata for settings dataclasses (MI-98, GUI-E4).

The same keys and unit rules as ``offaxisholo.ui_meta`` (K26) and ``nanofactorysystem.ui_meta``
(T186), so one form builder (``nfqt.forms.ParamForm``) serves all three libraries and settings are
interchangeable between them (maintainer decision of 2026-12-05). ``ui_field`` stores label, unit,
limits, step, decimals, help text, section, an "advanced" flag and the allowed choices under
``metadata["ui"]`` of a dataclass field; it changes no behaviour. A new setting needs only a new
field. ``tests/test_ui_meta.py`` checks that the key set equals the other libraries' when they are
installed.
"""

from __future__ import annotations

from dataclasses import MISSING, field, fields

__all__ = ["UI_KEYS", "UNIT_SUFFIXES", "COUNT_UNITS", "ui", "ui_field", "field_ui"]

#: Keys a field's ``metadata["ui"]`` may hold (identical in offaxisholo and nanofactorysystem).
UI_KEYS = ("label", "unit", "min", "max", "step", "decimals", "help", "section", "advanced",
           "choices")

#: Physical unit -> suffix the field name must end with.
UNIT_SUFFIXES = {"m": "_m", "µm": "_um", "nm": "_nm", "rad": "_rad", "s": "_s", "deg": "_deg"}

#: Units that count things; a field name needs no suffix for them.
COUNT_UNITS = ("px", "frames", "counts")


def ui(**values) -> dict:
    """Checked UI metadata dict (unknown keys raise ``KeyError``, unknown units ``ValueError``)."""
    unknown = set(values) - set(UI_KEYS)
    if unknown:
        raise KeyError(f"Unknown UI metadata keys {sorted(unknown)}; allowed: {UI_KEYS}")
    unit = values.get("unit")
    if unit is not None and unit not in UNIT_SUFFIXES and unit not in COUNT_UNITS:
        raise ValueError(f"Unknown unit {unit!r}; allowed: {sorted(UNIT_SUFFIXES) + list(COUNT_UNITS)}")
    return {key: value for key, value in values.items() if value is not None}


def ui_field(default=MISSING, *, default_factory=MISSING, metadata=None, **ui_values):
    """A ``dataclasses.field`` with UI metadata under ``metadata["ui"]``."""
    meta = dict(metadata or {})
    meta["ui"] = ui(**ui_values)
    if default_factory is not MISSING:
        return field(default_factory=default_factory, metadata=meta)
    if default is MISSING:
        return field(metadata=meta)
    return field(default=default, metadata=meta)


def field_ui(cls) -> dict:
    """``{field name: UI metadata}`` of a dataclass (empty dict for fields without)."""
    return {f.name: dict(f.metadata.get("ui", {})) for f in fields(cls)}
