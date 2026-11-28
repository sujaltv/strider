#!/usr/bin/env python3

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

RC = {
    "font.size": 6,
    "axes.labelpad": 2,
    "axes.linewidth": 0.6,
    "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5,
    "xtick.major.size": 2,
    "hatch.linewidth": 0.5,
    "hatch.color": "black",
    "pdf.fonttype": 42,
}
r"""Changes to the user's Matplotlib configuration: the smallest text that
stays legible in a cell, and thin lines to match it."""

_TEXT_WIDTH = 6.875
r"""Width of the text of the paper (WACV), in inches."""

_COLUMNS = 4
r"""Cells across the text width."""

_PADDING = 6 / 72
r"""Padding on either side of a cell, in inches."""

_ROW = 1.3
r"""Height of a row of cells, in inches."""

_ROW_GAP = 0.25
r"""Gap between two rows of cells, in inches."""

DASH = (0, (2, 1.5))
r"""The dash of a line that marks a value or splits groups."""

FAINT = 0.35
r"""Opacity of the training set where it stands beside a protocol, for
scale."""

EDGE = {"edgecolor": "black", "linewidth": 0.5}
r"""The outline of a bar, a box or a slice."""

ABOVE = {"ha": "center", "va": "bottom"}
r"""Alignment of a text that sits centred on top of a point."""

WHITE = ("white", "")
r"""A plain white fill; a fill is the colour of a face and its hatch."""

BLACK = ("black", "")
r"""A plain black fill."""


def size(rows: int, columns: int) -> tuple[float, float]:
    r"""Returns the size of a figure that spans cells of a table across the
    text width: ``columns`` quarters of the width less the padding of one
    cell, and ``rows`` rows with the gaps between them.

    :param int rows: Rows of cells.
    :param int columns: Columns of cells.

    :returns tuple[float, float]: Width and height, in inches.
    """

    width = columns * _TEXT_WIDTH / _COLUMNS - 2 * _PADDING
    height = rows * _ROW + (rows - 1) * _ROW_GAP

    return width, height


def fit(
    figsize: tuple[float, float], top: float, bottom: float
) -> tuple[float, tuple[float, float]]:
    r"""Returns how a chart without axes, drawn in data units from
    ``bottom`` to ``top``, fills a figure: it is as tall as the figure, or,
    in a figure narrower than one cell, as wide as it is in one cell, and
    centred upright in the spare height.

    :param tuple[float, float] figsize: Width and height, in inches.
    :param float top: Top of the chart, in data units.
    :param float bottom: Bottom of the chart, in data units.

    :returns tuple[float, tuple[float, float]]: Data units per point, and
        the bottom and the top of the figure, in data units.
    """

    width, height = figsize
    cell_w, cell_h = size(1, 1)
    scale = max(
        (top - bottom) / (72 * height),
        (top - bottom) * cell_w / cell_h / (72 * width),
    )
    spare = 72 * height * scale - (top - bottom)

    return scale, (bottom - spare / 2, top + spare / 2)


def ink(face: str, alpha: float = 1.0) -> str:
    r"""Returns the colour of text that reads on a face.

    :param str face: The face colour.
    :param float alpha: Opacity of the face, on white. Default: ``1.0``.

    :returns str: ``white`` on a dark face, else ``black``.
    """

    from matplotlib.colors import to_rgb

    red, green, blue = (alpha * c + 1 - alpha for c in to_rgb(face))

    return (
        "white"
        if 0.299 * red + 0.587 * green + 0.114 * blue < 0.5
        else "black"
    )


def thousands(y: float, _=None) -> str:
    r"""Returns the label of a count on an axis, thousands as ``4k``."""

    # a small count (of a small dataset) as it is
    return f"{y / 1000:g}k" if abs(y) >= 100 else f"{y:g}"


def subplots(size: tuple[float, float], rows: int = 1, **kwargs):
    r"""Returns a figure laid out to fill its size, and its axes, one per
    row. The y-axes keep their labels, but have no line and no tick marks.

    :param tuple[float, float] size: Width and height, in inches.
    :param int rows: Rows of axes. Default: ``1``.
    :param dict kwargs: Passed to :py:func:`matplotlib.pyplot.subplots`.

    :returns tuple[Figure, Axes]: The figure and its axes.
    """

    from matplotlib.pyplot import subplots as p_subplots

    fig, axes = p_subplots(
        rows, 1, figsize=size, layout="constrained", **kwargs
    )
    if rows == 1:
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01)
    else:
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0, hspace=0)

    for ax in fig.axes:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)

    return fig, axes


def canvas(
    size: tuple[float, float], scale: float, limits: tuple[float, float]
) -> tuple[Figure, Axes]:
    r"""Returns a figure and the axes that fill it, without axis lines, for
    a chart drawn in data units round the middle of the width.

    :param tuple[float, float] size: Width and height, in inches.
    :param float scale: Data units per point.
    :param tuple[float, float] limits: The bottom and the top of the
        figure, in data units.

    :returns tuple[Figure, Axes]: The figure and its axes.
    """

    from matplotlib.pyplot import figure

    fig = figure(figsize=size)
    ax = fig.add_axes((0, 0, 1, 1))
    half = 36 * size[0] * scale
    ax.set_xlim(-half, half)
    ax.set_ylim(*limits)
    ax.set_aspect("equal")
    ax.axis("off")

    return fig, ax


def save(fig: Figure, file: Path, extension: str) -> None:
    r"""Writes a figure atomically at its exact size, so that it drops into
    the cells of a table at 100%, and closes it.

    :param Figure fig: The figure.
    :param Path file: The file.
    :param str extension: ``pdf``, ``png`` or ``jpeg``.
    """

    from matplotlib.pyplot import close

    from strider.fs.utils import atomic

    # the temporary name hides the format, so it is given
    with atomic(file) as tmp:
        fig.savefig(tmp, format=extension, dpi=600)
    close(fig)


def outline_text(
    ax: Axes,
    text: str,
    xy: tuple[float, float],
    scale: float,
    centre_height: bool = False,
    align: str = "centre",
    size: float | None = None,
    box: bool = False,
    colour: str = "black",
) -> None:
    r"""Draws text as filled outlines rather than as font text, so that every
    PDF viewer draws it the same way. The text sits on its baseline unless
    centred on its height.

    :param Axes ax: The axes, in data units.
    :param str text: The text.
    :param tuple[float, float] xy: Where the anchor goes, in data units.
    :param float scale: Data units per point.
    :param bool centre_height: Whether to centre on the inked height rather
        than sit on the baseline. Default: ``False``.
    :param str align: Which part sits on the anchor across: ``centre``,
        ``left`` or ``right``. Default: ``"centre"``.
    :param float | None size: Size in points; the default if ``None``.
        Default: ``None``.
    :param bool box: Whether to put a white box behind the text. Default:
        ``False``.
    :param str colour: Colour of the text. Default: ``"black"``.
    """

    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.textpath import TextPath, TextToPath
    from matplotlib.transforms import Affine2D

    # a blank has no outline (and TextPath fails on one)
    if not text.strip():
        return

    prop = FontProperties(size=size)
    path = TextPath((0, 0), text, prop=prop)
    width = TextToPath().get_text_width_height_descent(
        text, prop, ismath=False
    )[0]
    extents = path.get_extents()
    dy = -(extents.y0 + extents.y1) / 2 if centre_height else 0.0
    dx = {"centre": width / 2, "left": 0, "right": width}[align]
    place = Affine2D().translate(-dx, dy).scale(scale).translate(*xy)

    if box:
        # clear of a hatch behind the text
        pad = 1.5
        ax.add_patch(
            Rectangle(
                (-pad, extents.y0 - pad),
                width + 2 * pad,
                extents.height + 2 * pad,
                facecolor="white",
                edgecolor="none",
                transform=place + ax.transData,
                zorder=3,
            )
        )

    ax.add_patch(
        PathPatch(
            path,
            facecolor=colour,
            edgecolor="none",
            transform=place + ax.transData,
            zorder=4,
        )
    )
