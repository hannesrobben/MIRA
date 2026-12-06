"""Structure.segment() and segment_structure() share one implementation (MI-71)."""

import numpy as np
import pytest

from mira.core.structure import StructureError
from mira.processing.detection import detect_structure
from mira.processing.segmentation import segment_structure

pytest.importorskip("cv2")


def _image():
    image = np.zeros((100, 100))
    image[20:80, 25:85] = 1.0 + np.linspace(0.0, 1.0, 60)[None, :]
    return image


@pytest.mark.parametrize("method", ["grid", "kmeans"])
def test_both_paths_give_the_same_segments_and_info(method):
    if method == "kmeans":
        pytest.importorskip("sklearn")
    a = detect_structure(_image(), pixel_size=(1.0, 1.0))
    b = detect_structure(_image(), pixel_size=(1.0, 1.0))
    via_structure = a.segment((2, 3), method=method)
    via_function = segment_structure(b, method, (2, 3))
    assert len(via_structure) == len(via_function) == 6
    for s1, s2 in zip(via_structure, via_function, strict=True):
        np.testing.assert_array_equal(s1.data.mask, s2.data.mask)
        assert s1.id == s2.id
    for structure in (a, b):
        assert structure.info["segmentation_method"] == method
        assert structure.info["segmentation_grid_shape"] == (2, 3)


def test_unknown_method_keeps_the_structure_error():
    structure = detect_structure(_image(), pixel_size=(1.0, 1.0))
    with pytest.raises(StructureError, match="Unknown segmentation method"):
        structure.segment((2, 2), method="voronoi")


def test_grid_segmentation_of_an_empty_structure_raises():
    """MI-101: an empty mask is an error, not an empty segment list."""
    import numpy.ma as ma

    from mira.core.structure import Structure
    from mira.utils.exceptions import SegmentationError

    empty = Structure(data=ma.masked_array(np.zeros((10, 10)), mask=np.ones((10, 10), bool)),
                      pixel_size=(1.0, 1.0))
    with pytest.raises(SegmentationError, match="without pixels"):
        segment_structure(empty, "grid", (2, 2))
