"""
Detection and grid segmentation of multi-level structures (MI-80).

Synthetic case of MI-73: 2 x 2 quadrants with levels 1, 2, 3, 4 on a
background of 0. Otsu puts the threshold between levels 1 and 2, so the
level-1 quadrant is lost and the mask becomes an L (six corner points).
"""

import numpy as np
import pytest

from mira.processing.detection import detect_structure
from mira.processing.segmentation import segment_structure
from mira.utils.exceptions import SegmentationError

pytest.importorskip("cv2")


def quadrants():
    image = np.zeros((120, 120))
    image[20:60, 20:60] = 1.0
    image[20:60, 60:100] = 2.0
    image[60:100, 20:60] = 3.0
    image[60:100, 60:100] = 4.0
    return image


def test_otsu_cuts_the_lowest_level_and_segmentation_refuses():
    structure = detect_structure(quadrants(), pixel_size=(1.0, 1.0))
    assert (~structure.data.mask).sum() == 3 * 40 * 40  # level 1 lost
    with pytest.raises(
        SegmentationError, match="2 of 4 segments.*threshold_method='manual'"
    ):
        segment_structure(structure, "grid", (2, 2))


def test_manual_threshold_gives_four_segments_with_their_levels():
    structure = detect_structure(
        quadrants(),
        pixel_size=(1.0, 1.0),
        threshold_method="manual",
        threshold_value=0.5,
    )
    segments = segment_structure(structure, "grid", (2, 2))
    assert [int((~s.data.mask).sum()) for s in segments] == [1600] * 4
    assert [float(s.data.mean()) for s in segments] == [1.0, 2.0, 3.0, 4.0]


def test_single_level_rectangle_is_unchanged():
    image = np.zeros((80, 80))
    image[10:70, 15:65] = 2.0
    segments = segment_structure(
        detect_structure(image, pixel_size=(1.0, 1.0)), "grid", (2, 3)
    )
    assert (
        len(segments) == 6
        and sum(int((~s.data.mask).sum()) for s in segments) == 60 * 50
    )
