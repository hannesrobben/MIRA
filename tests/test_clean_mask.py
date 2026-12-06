"""clean_structure_mask without the deprecated scikit-image argument (MI-84)."""

import warnings

import numpy as np
from scipy.ndimage import label

from mira.processing.detection import clean_structure_mask


def _reference(mask, min_size):
    """Objects with fewer than min_size pixels removed (the former behaviour)."""
    labeled, n = label(mask)
    out = mask.copy()
    for i in range(1, n + 1):
        component = labeled == i
        if component.sum() < min_size:
            out[component] = False
    return out


def test_same_objects_removed_and_no_future_warning():
    rng = np.random.default_rng(84)
    for min_size in (1, 2, 5, 17):
        mask = rng.random((64, 64)) > 0.7
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            cleaned = clean_structure_mask(mask, remove_small=True, min_size=min_size,
                                           fill_holes=False, keep_largest=False)
        np.testing.assert_array_equal(cleaned, _reference(mask, min_size))


def test_object_of_exactly_min_size_is_kept():
    mask = np.zeros((10, 10), bool)
    mask[1:3, 1:3] = True   # 4 pixels
    mask[6, 6:9] = True     # 3 pixels
    cleaned = clean_structure_mask(mask, min_size=4, fill_holes=False, keep_largest=False)
    assert cleaned[1:3, 1:3].all() and not cleaned[6, 6:9].any()
