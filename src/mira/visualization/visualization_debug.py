import matplotlib.pyplot as plt
import os


def plot_structure_properties(
    structure, reference_structure=None, suptitle=None, save_path=None
) -> None:
    # shortcut for plotting
    if suptitle is None:
        suptitle = "Image Processing Steps"

    fig, axs = plt.subplots(2, 2, figsize=(20, 10))
    fig.suptitle(suptitle, fontsize=16)
    axs[0, 0].imshow(structure.data, cmap="gray")
    axs[0, 0].set_title("Original Image")
    axs[0, 1].imshow(structure.mask, cmap="gray")
    axs[0, 1].set_title("structure Image")
    # axs[1, 0].imshow(structure.corner_points, cmap="gray")
    # axs[1, 0].set_title("edges Image")
    # axs[1, 1].imshow(structure.bounds, cmap="gray")
    # axs[1, 1].set_title("Bound Image")
    if save_path is not None:
        plt.savefig(os.path.join(save_path, f"{suptitle}_debug.png"))
    else:
        plt.show()
    if reference_structure is not None:
        fig, axs = plt.subplots(2, 2, figsize=(20, 10))
        fig.suptitle(suptitle, fontsize=16)
        axs[0, 0].imshow(reference_structure.data, cmap="gray")
        axs[0, 0].set_title("Original Image")
        axs[0, 1].imshow(reference_structure.structure_mask, cmap="gray")
        axs[0, 1].set_title("structure Image")
        axs[1, 0].imshow(reference_structure._edges, cmap="gray")
        axs[1, 0].set_title("edges Image")
        axs[1, 1].imshow(reference_structure._edge_continuous, cmap="gray")
        axs[1, 1].set_title("edges continuous Image")
        plt.show()


# ---------------------------------------------------------------------------
# Detection debug plot: every step of structure detection in one figure
# ---------------------------------------------------------------------------

from dataclasses import dataclass  # noqa: E402

import numpy as np  # noqa: E402

#: Default colour maps of the panel kinds; override with ``cmaps={...}``.
DETECTION_DEBUG_CMAPS = {
    "data": None,  # None: style.cmap
    "mask": "gray",
    "edges": "gray",
    "segments": "tab20",
}

DETECTION_PANEL_TITLES = (
    "1 input data",
    "2 histogram",
    "3 raw mask",
    "4 cleaned mask",
    "5 detected structure",
    "6 edges",
    "7 segments",
    "parameters",
)


@dataclass
class DetectionDebugResult:
    """
    Result of :func:`plot_detection_debug`.

    Attributes:
        figure:     The debug figure.
        structure:  The structure shown (detected here or passed in).
        raw_mask:   Mask of the detection method before cleaning.
        mask:       Mask after ``clean_structure_mask``.
        threshold:  Threshold level ("threshold" method), else None.
        edge_angles_deg: Angles of the top and bottom edge from the corner
                    points (rotation of the structure in the image), or None.
    """

    figure: plt.Figure
    structure: object
    raw_mask: np.ndarray
    mask: np.ndarray
    threshold: float | None
    edge_angles_deg: tuple[float, float] | None


def _edge_angles(corners) -> tuple[float, float] | None:
    """Angles (deg) of the top (tl → tr) and bottom (bl → br) edges."""
    if corners is None or len(corners) != 4:
        return None
    tl, tr, br, bl = (np.asarray(c, dtype=float) for c in corners)

    def angle(left, right):
        return float(np.degrees(np.arctan2(right[0] - left[0], right[1] - left[1])))

    return angle(tl, tr), angle(bl, br)


def _segment_labels(structure, shape) -> np.ndarray | None:
    if not getattr(structure, "segments", None):
        return None
    labels = np.full(shape, np.nan)
    for number, segment in enumerate(structure.segments):
        inside = ~np.ma.getmaskarray(segment.data)
        if inside.shape == shape:
            labels[inside] = getattr(segment, "id", number)
    return labels


def plot_detection_debug(
    image_data,
    method: str = "threshold",
    *,
    detection: dict | None = None,
    intensity=None,
    pixel_size: tuple[float, float] | None = None,
    pixel_size_unit: str = "µm",
    structure=None,
    segments: tuple[int, int] | None = None,
    segmentation_method: str = "grid",
    edge_method: str = "sobel",
    cmaps: dict | None = None,
    overlay_color: str = "red",
    show_parameters: bool = True,
    style=None,
    **settings,
) -> DetectionDebugResult:
    """
    Structure detection step by step: input, histogram with the threshold,
    raw and cleaned mask, the detected structure with contour, bounding box,
    centre and corner points, edges, segments and the numbers behind them.

    All image panels use pixel coordinates (so overlays line up); the scale
    bar (``scale_bar=True``) uses ``pixel_size``.

    Args:
        image_data:     ImageData or 2D array that is detected on.
        method:         "threshold", "intensity" or "adaptive" (as
                        ``mira.processing.detection.detect_structure``).
        detection:      Keyword arguments of the detection, e.g.
                        ``{"threshold_method": "percentile", "percentile": 20}``
                        or ``{"min_size": 200}`` (also passed to
                        ``clean_structure_mask``).
        intensity:      Intensity image, needed for ``method="intensity"``.
        pixel_size:     (dy, dx); default from ImageData, else (1, 1) px.
        pixel_size_unit: Unit of ``pixel_size`` (labels only, no scaling).
        structure:      An already detected Structure to show in panels 5
                        and 7 (panels 3 and 4 are recomputed with
                        ``method`` / ``detection``).
        segments:       (rows, cols): segment the structure for panel 7.
        segmentation_method: "grid", "kmeans" or "watershed".
        edge_method:    Method of ``detect_edges`` for panel 6.
        cmaps:          Colour map per panel kind (keys of
                        ``DETECTION_DEBUG_CMAPS``); "data" defaults to
                        ``style.cmap``.
        overlay_color:  Colour of contour, box and corner markers.
        show_parameters: Fill the last panel with the numbers.
        style:          ``PlotStyle``; any of its fields also as keyword
                        (``fontsize``, ``figsize``, ``dpi``, ``cmap``,
                        ``clip_percentile``, ``scale_bar``, ``title``,
                        ``save_path``, ``show``, ...).

    Returns:
        DetectionDebugResult with the figure, structure, masks and numbers.
    """
    from matplotlib import patches

    from ..core.image import ImageData
    from ..core.structure import Structure
    from ..processing.detection import (
        adaptive_detection,
        clean_structure_mask,
        detect_edges,
        intensity_detection,
        threshold_level,
    )
    from ..utils.exceptions import ValidationError
    from .plotter_2d import plot_image
    from .style import finish_figure, resolve_style

    defaults = {"fontsize": 11.0, "figsize": (22, 10)}
    style = resolve_style(style, defaults, **settings)
    unknown = sorted(set(cmaps or {}) - set(DETECTION_DEBUG_CMAPS))
    if unknown:
        raise TypeError(
            f"unknown cmaps key(s) {unknown}; valid: {list(DETECTION_DEBUG_CMAPS)}"
        )
    maps = {**DETECTION_DEBUG_CMAPS, **(cmaps or {})}
    maps = {k: (v if v is not None else style.cmap) for k, v in maps.items()}
    detection = dict(detection or {})

    data = image_data.data if isinstance(image_data, ImageData) else image_data
    data = np.asarray(np.ma.filled(np.ma.asarray(data, dtype=float), np.nan))
    if pixel_size is None and isinstance(image_data, ImageData):
        pixel_size = image_data.pixel_size
    if pixel_size is None:
        pixel_size, pixel_size_unit = (1.0, 1.0), "px"
    pixel_size = tuple(float(v) for v in pixel_size)

    # --- the detection steps ---
    threshold = None
    if method == "threshold":
        threshold = threshold_level(
            data,
            detection.get("threshold_method", "otsu"),
            detection.get("threshold_value"),
            detection.get("percentile", 10.0),
        )
        raw_mask = data > threshold
    elif method == "intensity":
        if intensity is None:
            raise ValidationError("method='intensity' needs the intensity image")
        intensity_values = (
            intensity.data if isinstance(intensity, ImageData) else intensity
        )
        raw_mask = intensity_detection(data, np.asarray(intensity_values), **detection)
    elif method == "adaptive":
        raw_mask = adaptive_detection(data, **detection)
    else:
        raise ValidationError(f"Unknown detection method: {method}")
    mask = clean_structure_mask(raw_mask, **detection)
    if structure is None:
        structure = Structure(
            data=np.ma.masked_array(data, mask=~mask), pixel_size=pixel_size
        )
    if segments is not None:
        structure.segment(segments, method=segmentation_method)
    shown_mask = structure.mask
    try:
        corners = structure.corner_points
    except Exception:  # corner search can fail on odd masks; debug must not
        corners = None
    angles = _edge_angles(corners)
    edges = detect_edges(data, method=edge_method)

    # --- figure ---
    fig, axes = plt.subplots(2, 4, figsize=style.figsize)
    axes = axes.ravel()
    fontsize = style.fontsize
    panel = resolve_style(style, title=None, save_path=None, show=False)

    def image(index, values, cmap, label=None, title=None, **extra):
        local = resolve_style(panel, cmap=cmap, colorbar_label=label, **extra)
        plot_image(
            values,
            ax=axes[index],
            pixel_size=pixel_size,
            pixel_size_unit=pixel_size_unit,
            physical_axes=False,
            style=local,
            title=title or DETECTION_PANEL_TITLES[index],
        )

    def contour(ax, values):
        if np.any(values) and not np.all(values):
            ax.contour(values.astype(float), levels=[0.5], colors=overlay_color,
                       linewidths=1.0)

    image(0, data, maps["data"])

    ax = axes[1]
    finite = data[np.isfinite(data)]
    ax.hist(finite, bins=128, color="0.4")
    if threshold is not None:
        ax.axvline(threshold, color=overlay_color, linestyle="--",
                   label=f"threshold {threshold:.4g}")
        ax.legend(fontsize=max(fontsize - 3, 1))
    ax.set_title(DETECTION_PANEL_TITLES[1])
    ax.set_xlabel("value")
    ax.set_ylabel("pixels")
    ax.set_yscale("log")
    from .style import style_axes

    style_axes(ax, fontsize)

    binary = {"colorbar": False, "clip_percentile": False, "vmin": 0, "vmax": 1}
    image(2, raw_mask.astype(float), maps["mask"],
          title=f"{DETECTION_PANEL_TITLES[2]} ({method})", **binary)
    image(3, mask.astype(float), maps["mask"], **binary)

    image(4, data, maps["data"])
    ax = axes[4]
    contour(ax, shown_mask)
    rows, cols = structure.bounds
    if rows.stop > rows.start and cols.stop > cols.start:
        ax.add_patch(patches.Rectangle(
            (cols.start - 0.5, rows.start - 0.5), cols.stop - cols.start,
            rows.stop - rows.start, fill=False, edgecolor=overlay_color,
            linestyle=":", linewidth=1.0))
    cy, cx = structure.center
    ax.plot([cx], [cy], "o", color=overlay_color, markersize=5)
    if corners is not None:
        for number, (y, x) in enumerate(corners):
            ax.plot([x], [y], "+", color=overlay_color, markersize=10)
            ax.annotate(("tl", "tr", "br", "bl")[number] if len(corners) == 4
                        else str(number), (x, y), color=overlay_color,
                        fontsize=max(fontsize - 3, 1), xytext=(4, 4),
                        textcoords="offset points")

    image(5, edges.astype(float), maps["edges"], **binary)
    contour(axes[5], shown_mask)

    labels = _segment_labels(structure, data.shape)
    if labels is not None:
        image(6, labels, maps["segments"], colorbar=False, clip_percentile=False)
        for segment in structure.segments:
            inside = ~np.ma.getmaskarray(segment.data)
            if inside.shape == data.shape and inside.any():
                y, x = np.argwhere(inside).mean(axis=0)
                axes[6].text(x, y, str(segment.id), ha="center", va="center",
                             color="black", fontsize=max(fontsize - 2, 1))
    else:
        ax = axes[6]
        ax.set_title(DETECTION_PANEL_TITLES[6], fontsize=fontsize)
        ax.text(0.5, 0.5, "no segments\n(segments=(rows, cols))", ha="center",
                va="center", transform=ax.transAxes, color="0.4",
                fontsize=max(fontsize - 2, 1))
        ax.set_xticks([])
        ax.set_yticks([])

    ax = axes[7]
    ax.axis("off")
    ax.set_title(DETECTION_PANEL_TITLES[7], fontsize=fontsize)
    if show_parameters:
        unit = pixel_size_unit
        rows_text = [
            ("method", method),
            ("detection", ", ".join(f"{k}={v}" for k, v in detection.items()) or "defaults"),
            ("threshold", "–" if threshold is None else f"{threshold:.5g}"),
            ("pixels raw / cleaned", f"{int(raw_mask.sum())} / {int(mask.sum())}"),
            ("structure pixels", f"{int(shown_mask.sum())}"),
            ("area", f"{structure.area:.5g} {unit}²"),
            ("centre (y, x)", f"({cy:.1f}, {cx:.1f}) px"),
            ("bounds rows / cols", f"{rows.start}..{rows.stop} / {cols.start}..{cols.stop}"),
            ("pixel size (dy, dx)", f"({pixel_size[0]:g}, {pixel_size[1]:g}) {unit}"),
            ("segments", str(len(structure.segments))),
        ]
        if angles is not None:
            rows_text.append(("edge angles top / bottom", f"{angles[0]:.3f}° / {angles[1]:.3f}°"))
        if corners is not None:
            rows_text.append(("corners (y, x)", "; ".join(
                f"({y:.0f}, {x:.0f})" for y, x in corners)))
        text = "\n".join(f"{name}: {value}" for name, value in rows_text)
        ax.text(0.0, 1.0, text, ha="left", va="top", transform=ax.transAxes,
                fontsize=max(fontsize - 2, 1), family="monospace", wrap=True)

    fig.suptitle(style.title or "Structure detection debug", fontsize=fontsize + 4)
    fig.tight_layout()
    finish_figure(fig, style)
    return DetectionDebugResult(fig, structure, raw_mask, mask, threshold, angles)


def plot_processor_debug(processor, data_type: str = "auto", *, method: str | None = None,
                         detection: dict | None = None, **kwargs) -> DetectionDebugResult:
    """
    :func:`plot_detection_debug` for a ``StructureProcessor``: its data,
    intensity image, pixel size, detection method and (if already detected)
    its structure with segments.

    Args:
        processor: ``StructureProcessor`` with loaded data.
        data_type: "phase", "height" or "auto" (phase if loaded, else height;
                   never asks interactively).
        method:    Detection method; default: the processor's configured one.
        detection: Detection keyword arguments (see plot_detection_debug).
        **kwargs:  Further arguments of plot_detection_debug and plot settings.
    """
    from ..utils.exceptions import ValidationError

    if data_type == "auto":
        data_type = "phase" if processor.phase_data is not None else "height"
    data = processor.phase_data if data_type == "phase" else processor.height_data
    if data is None:
        raise ValidationError(f"no {data_type} data loaded")
    kwargs.setdefault("structure", processor.structure)
    return plot_detection_debug(
        data,
        method or processor.structure_detection_method,
        detection=detection,
        intensity=processor.intensity_data,
        **kwargs,
    )
