"""No silent default refractive index (MI-82, G7)."""

import warnings

import numpy as np
import pytest

from mira.processing.phase_retrieval import (
    PUBLICATION_N_RESIN,
    convert_height_to_phase,
    convert_phase_to_height,
)
from mira.processor import StructureProcessor

PHASE = np.zeros((16, 16))


def test_missing_index_warns_and_keeps_the_publication_value():
    phase = np.linspace(0.0, 3.0, 12).reshape(3, 4)
    with pytest.warns(UserWarning, match="n_resin not given.*1.52"):
        implicit = convert_phase_to_height(phase)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an explicit index gives no warning
        explicit = convert_phase_to_height(phase, n_resin=PUBLICATION_N_RESIN)
    np.testing.assert_array_equal(implicit, explicit)  # numbers unchanged
    with pytest.warns(UserWarning, match="convert_height_to_phase"):
        back = convert_height_to_phase(explicit)
    np.testing.assert_allclose(back, phase)


def test_processor_without_index_warns():
    with pytest.warns(UserWarning, match="StructureProcessor"):
        processor = StructureProcessor(phase_data=PHASE, pixel_size=(1e-7, 1e-7))
    assert processor.n_resin == PUBLICATION_N_RESIN
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        explicit = StructureProcessor(phase_data=PHASE, pixel_size=(1e-7, 1e-7), n_resin=1.508)
    assert explicit.n_resin == 1.508
