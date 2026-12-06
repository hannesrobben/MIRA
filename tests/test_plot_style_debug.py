"""Plot style of plot_image and the structure detection debug plot."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from mira.core.image import ImageData
from mira.processing.detection import threshold_detection, threshold_level
from mira.visualization import (
    PlotStyle,
    plot_detection_debug,
    plot_image,
    resolve_style,
)
from mira.visualization.visualization_debug import DETECTION_PANEL_TITLES


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _square(n=80, size=40, level=1.0, noise=0.02, seed=1):
    rng = np.random.default_rng(seed)
    data = noise * rng.standard_normal((n, n))
    start = (n - size) // 2
    data[start:start + size, start:start + size] += level
    return data


def test_plot_image_takes_every_setting_per_call(tmp_path):
    data = np.arange(60 * 40, dtype=float).reshape(40, 60)
    path = tmp_path / "image.png"
    fig = plot_image(data, title="t", cmap="gray", pixel_size=(0.5, 0.25),
                     pixel_size_unit="µm", physical_axes=True, colorbar_label="rad",
                     fontsize=20, figsize=(5, 4), clip_percentile=(5, 95),
                     scale_bar=True, scale_bar_location="lower right",
                     save_path=str(path))
    ax = fig.axes[0]
    assert path.exists()
    assert ax.images[0].get_extent() == pytest.approx([0, 15.0, 20.0, 0])  # (dy, dx)
    assert ax.images[0].get_clim() == pytest.approx(tuple(np.percentile(data, [5, 95])))
    assert ax.title.get_fontsize() == 20 and ax.xaxis.label.get_fontsize() == 18
    assert tuple(fig.get_size_inches()) == (5, 4)
    assert [t.get_text() for t in ax.texts] == ["2 µm"]  # 15 µm × 0.2 → 2 µm (MIRA keeps the unit)


def test_plot_image_keeps_the_old_keywords_and_a_style():
    style = PlotStyle(cmap="magma", fontsize=9)
    fig = plot_image(np.ones((4, 4)), style=style, font_size=15)
    ax = fig.axes[0]
    assert ax.images[0].get_cmap().name == "magma"  # the style fills unset arguments
    assert ax.title.get_fontsize() == 15  # the old keyword font_size still works
    assert plot_image(np.ones((4, 4))).axes[0].get_title() == "Image Data"  # old default
    assert resolve_style(style, cmap="gray").cmap == "gray"


def test_threshold_level_is_the_level_threshold_detection_uses():
    data = _square()
    for kw in ({"threshold_method": "otsu"},
               {"threshold_method": "percentile", "percentile": 30},
               {"threshold_method": "manual", "threshold_value": 0.5}):
        level = threshold_level(data, **kw)
        assert np.array_equal(threshold_detection(data, **kw), data > level)


def test_detection_debug_shows_every_step(tmp_path):
    data = ImageData(_square(), pixel_size=(0.1, 0.1))
    path = tmp_path / "debug" / "detection.png"
    result = plot_detection_debug(data, detection={"threshold_method": "otsu"},
                                  segments=(2, 2), pixel_size_unit="µm",
                                  cmaps={"segments": "tab10"}, fontsize=9,
                                  save_path=str(path))
    assert path.exists()
    titles = [ax.get_title() for ax in result.figure.axes if ax.get_title()]
    for title in DETECTION_PANEL_TITLES:
        assert any(t.startswith(title) for t in titles), title
    assert result.mask.sum() == 40 * 40 and len(result.structure.segments) == 4
    assert 0.02 < result.threshold < 1.0
    assert result.edge_angles_deg == pytest.approx((0.0, 0.0), abs=1.0)
    parameters = next(ax for ax in result.figure.axes if ax.get_title() == "parameters")
    text = parameters.texts[0].get_text()
    assert "area: 16 µm²" in text and "segments: 4" in text
    mask_ax = next(ax for ax in result.figure.axes if ax.get_title() == DETECTION_PANEL_TITLES[3])
    assert mask_ax.images[0].get_cmap().name == "gray" and mask_ax.images[0].colorbar is None
    segment_ax = next(ax for ax in result.figure.axes if ax.get_title() == DETECTION_PANEL_TITLES[6])
    ids = segment_ax.images[0].get_array()
    assert set(np.unique(ids[~np.isnan(ids)])) == {s.id for s in result.structure.segments}
    with pytest.raises(TypeError, match="cmaps"):
        plot_detection_debug(data, cmaps={"segment": "gray"})


def test_detection_debug_without_segments_and_pixel_size():
    result = plot_detection_debug(_square(), detection={"threshold_method": "manual",
                                                        "threshold_value": 0.5})
    notes = [t.get_text() for ax in result.figure.axes for t in ax.texts]
    assert any(n.startswith("no segments") for n in notes)
    assert result.threshold == 0.5


def test_processor_debug_uses_the_processor_data():
    from mira.processor import StructureProcessor
    from mira.visualization import plot_processor_debug

    processor = StructureProcessor(phase_data=_square(), pixel_size=(0.1, 0.1))
    result = plot_processor_debug(processor, method="threshold",
                                  detection={"threshold_method": "otsu"})
    assert result.mask.sum() == 40 * 40
