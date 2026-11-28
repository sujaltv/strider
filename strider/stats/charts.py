#!/usr/bin/env python3

from __future__ import annotations

from typing import TYPE_CHECKING

from .style import (
    ABOVE,
    BLACK,
    DASH,
    EDGE,
    FAINT,
    WHITE,
    canvas,
    ink,
    outline_text,
    size,
    subplots,
    thousands,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch, Wedge

_CROSSES = "xxxxx"
r"""Hatch of the subjects seen in both environments in the rings; drawn
with thicker lines than the other hatches there, to read as crosses."""

_ENVIRONMENTS = {
    "indoor": WHITE,
    "both": ("white", _CROSSES),
    "outdoor": BLACK,
}
r"""Fill of each environment in the rings, in the order drawn."""

_SIDES = {
    "Gallery": ("white", "." * 12),
    "Probe": ("white", "/" * 12),
}
r"""Fill of the gallery and of the probe in the rings: dense hatches, to
read in narrow parts."""


def __thicken(patch: Patch) -> Patch:
    r"""Returns a patch, its hatch thickened if it is of crosses."""

    if patch.get_hatch() == _CROSSES:
        patch.set_hatch_linewidth(0.6)

    return patch


def legend(
    ax: Axes,
    fills: dict[str, tuple[str, str]],
    linewidth: float = 0.5,
    **kwargs,
) -> None:
    r"""Draws the key of some fills, without a frame, in the top right
    corner.

    :param Axes ax: The axes.
    :param dict[str, tuple[str, str]] fills: Face colour and hatch of every
        label, in order.
    :param float linewidth: Width of the edge of a box. Default: ``0.5``.
    :param dict kwargs: Passed to :py:meth:`matplotlib.axes.Axes.legend`, in
        place of the defaults here.
    """

    from matplotlib.patches import Patch

    handles = [
        __thicken(
            Patch(
                facecolor=face,
                hatch=hatch,
                edgecolor="black",
                linewidth=linewidth,
                label=label,
            )
        )
        for label, (face, hatch) in fills.items()
    ]
    shape = {
        "frameon": False,
        "loc": "upper right",
        "fontsize": 4.5,
        "handlelength": 1.2,
        "handleheight": 0.9,
    }
    ax.legend(handles=handles, **shape | kwargs)


def mark_median(ax: Axes, value: float, text: str) -> None:
    r"""Marks a median with a dashed line, labelled at the top just right of
    it.

    :param Axes ax: The axes.
    :param float value: The median.
    :param str text: The label.
    """

    ax.axvline(value, color="black", linestyle=DASH, linewidth=0.6)
    ax.annotate(
        text,
        (value, 0.97),
        xycoords=("data", "axes fraction"),
        xytext=(2, 0),
        textcoords="offset points",
        va="top",
    )


def divide(axes: tuple[Axes, ...], x: float, linestyle=DASH) -> None:
    r"""Splits groups of bars with an upright line through some axes.

    :param tuple[Axes, ...] axes: The axes.
    :param float x: Where the line goes.
    :param linestyle: Style of the line. Default: :py:data:`DASH`.
    """

    for ax in axes:
        ax.axvline(x, color="black", linestyle=linestyle, linewidth=0.5)


def bars(
    ax: Axes,
    items: list[tuple[str, int]],
    fills: list[tuple[str, str]],
    fontsize: float | None = None,
) -> None:
    r"""Draws one bar of clips per group, with the count on top of each.

    :param Axes ax: The axes.
    :param list[tuple[str, int]] items: The name and the count of every
        group, in order.
    :param list[tuple[str, str]] fills: Face colour and hatch of every bar.
    :param float | None fontsize: Size of the counts; the default if
        ``None``. Default: ``None``.
    """

    from matplotlib.ticker import FuncFormatter

    peak = max(v for _, v in items)

    for i, ((_, v), (face, hatch)) in enumerate(zip(items, fills)):
        # denser hatching than full-size figures, to suit the cell
        ax.bar(
            i,
            v,
            color=face,
            hatch=hatch * 2,
            width=0.65,
            **EDGE,
        )
        ax.text(i, v + peak * 0.02, f"{v:,}", fontsize=fontsize, **ABOVE)

    ax.set_xticks(range(len(items)), [k for k, _ in items])
    # small names, so that they sit side by side
    ax.tick_params(axis="x", labelsize=4.5)
    ax.set_ylim(0, peak * 1.12)
    ax.yaxis.set_major_formatter(FuncFormatter(thousands))
    ax.set_ylabel("Clips")


def phase_bars(
    ax: Axes,
    names: list[str],
    phases: list[list[int]],
    offset: float,
    margin: float,
    fontsize: float,
) -> None:
    r"""Draws bars of clips, phase 1 (white) under phase 2 (black), with the
    count above each bar and a key.

    :param Axes ax: The axes.
    :param list[str] names: The groups, in order.
    :param list[list[int]] phases: Clips per group, of phase 1 and of phase
        2.
    :param float offset: Gap between a bar and its count, as a share of the
        tallest bar.
    :param float margin: Room above the tallest bar, as a share of it.
    :param float fontsize: Size of the names under the bars.
    """

    from matplotlib.ticker import FuncFormatter
    from numpy import arange, array

    xs = arange(len(names))
    one, two = array(phases[0]), array(phases[1])
    total = one + two
    peak = total.max()

    for base, values, (face, hatch) in ((0, one, WHITE), (one, two, BLACK)):
        ax.bar(
            xs,
            values,
            bottom=base,
            width=0.7,
            color=face,
            hatch=hatch,
            edgecolor="black",
            linewidth=0.4,
        )

    for x, v in zip(xs, total):
        if v:
            ax.text(x, v + peak * offset, f"{v:,}", fontsize=4.5, **ABOVE)

    legend(
        ax,
        {"Phase 1": WHITE, "Phase 2": BLACK},
        linewidth=0.4,
        borderaxespad=0.1,
    )
    ax.set_xticks(xs, names, fontsize=fontsize)
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, peak * (1 + margin))
    ax.yaxis.set_major_formatter(FuncFormatter(thousands))
    ax.set_ylabel("Clips")


def mirror(
    size: tuple[float, float], labelsize: float | None = None
) -> tuple[Figure, Axes, Axes]:
    r"""Returns a figure with two axes on one x-axis, for bars that stand on
    a baseline and bars that hang from it (see :py:func:`join`). Every bar
    carries its value, so the y-axes have no ticks.

    :param tuple[float, float] size: Width and height, in inches.
    :param float | None labelsize: Size of the names under the bars; the
        default if ``None``. Default: ``None``.

    :returns tuple[Figure, Axes, Axes]: The figure, the upper axes and the
        lower axes.
    """

    fig, (ax, bx) = subplots(size, 2, sharex=True)
    names = {} if labelsize is None else {"labelsize": labelsize}

    for a in (ax, bx):
        a.set_yticks([])
        a.tick_params(axis="x", length=0, **names)

    return fig, ax, bx


def join(fig: Figure, ax: Axes, bx: Axes, quantity: str | None = None) -> None:
    r"""Hangs the lower axes of :py:func:`mirror` from the upper axes'
    baseline: lays the figure out once, freezes the layout, and closes the
    gap that it leaves, so that the two share a line.

    :param Figure fig: The figure.
    :param Axes ax: The upper axes.
    :param Axes bx: The lower axes, whose values hang down.
    :param str | None quantity: What both halves measure, written across
        them, with the upper half named ``Evaluation`` and the lower
        ``Training``; the axes keep their own labels if ``None``. Default:
        ``None``.
    """

    if quantity is not None:
        ax.set_ylabel("Evaluation", fontsize=5)
        bx.set_ylabel("Training", fontsize=5)
        across = fig.supylabel(quantity, fontsize=5)

    bx.invert_yaxis()
    bx.spines["bottom"].set_visible(False)

    fig.canvas.draw()
    fig.set_layout_engine("none")
    a, b = ax.get_position(), bx.get_position()
    bx.set_position([b.x0, b.y0, b.width, a.y0 - b.y0])

    if quantity is not None:
        # centred on the shared line
        across.set_y(a.y0)
        across.set_va("center")


def ended(
    ax: Axes,
    xs: list[float],
    values: list[float],
    face: str,
    peak: float,
    hanging: bool = False,
) -> None:
    r"""Draws bars with each value just beyond the end of its bar.

    :param Axes ax: The axes.
    :param list[float] xs: Position of each bar.
    :param list[float] values: Height of each bar.
    :param str face: Face colour of the bars.
    :param float peak: The tallest bar of the axes, which sets the room for
        the values.
    :param bool hanging: Whether the bars hang (see :py:func:`join`); they
        are then faint, as the training set is. Default: ``False``.
    """

    alpha = FAINT if hanging else 1.0
    ax.bar(xs, values, 0.6, color=face, alpha=alpha, **EDGE)
    for x, v in zip(xs, values):
        ax.text(
            x,
            v + peak * 0.03,
            f"{v:.1f}",
            ha="center",
            va="top" if hanging else "bottom",
            fontsize=5,
            # faint, yet legible
            alpha=max(alpha, 0.6),
        )
    ax.set_ylim(0, peak * 1.25)


def stacked(
    ax: Axes,
    xs: list[float],
    fills: list[tuple[str, str]],
    heights: list[list[float]],
    fmt: str,
    width: float,
    alpha: float = 1.0,
) -> list[float]:
    r"""Draws stacked bars, one per column, each part counted inside its
    segment.

    :param Axes ax: The axes.
    :param list[float] xs: Position of each column.
    :param list[tuple[str, str]] fills: Face colour and hatch of each part,
        bottom first.
    :param list[list[float]] heights: Per part, the height of the segment
        of each column.
    :param str fmt: Format of the counts.
    :param float width: Width of a bar, in data units.
    :param float alpha: Opacity of the bars and their counts. Default:
        ``1.0``.

    :returns list[float]: The height of each column.
    """

    bottom = [0] * len(xs)

    for (face, hatch), values in zip(fills, heights):
        ax.bar(
            xs,
            values,
            width,
            bottom=bottom,
            color=face,
            hatch=hatch,
            alpha=alpha,
            **EDGE,
        )
        for x, b, v in zip(xs, bottom, values):
            if not v:
                continue
            ax.text(
                x,
                b + v / 2,
                format(v, fmt),
                ha="center",
                va="center",
                fontsize=5,
                color=ink(face, alpha),
                alpha=alpha,
                zorder=4,
                # a white box clears the hatching behind the count
                bbox=(
                    {"fc": "white", "ec": "none", "pad": 0.9}
                    if hatch
                    else None
                ),
            )
        bottom = [a + b for a, b in zip(bottom, values)]

    return bottom


def beside_short_segments(fig: Figure, axes: tuple[Axes, ...]) -> None:
    r"""Moves each count of :py:func:`stacked` that is taller than its
    segment to just right of the bar, so that no count crosses the edges of
    a segment; the counts moved beside one bar are spread apart.

    :param Figure fig: The laid-out figure.
    :param tuple[Axes, ...] axes: The axes whose counts to check.
    """

    from matplotlib.transforms import ScaledTranslation

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    for ax in axes:
        moved = {}
        for t in ax.texts:
            x, y = ax.transData.transform(t.get_position())
            segment = next(
                (
                    p
                    for p in ax.patches
                    if p.get_window_extent().contains(x, y)
                ),
                None,
            )
            if segment is None or (
                t.get_window_extent(renderer).height
                < segment.get_window_extent().height
            ):
                continue
            # black on white beside the bar, keeping its opacity
            t.set_position(
                (segment.get_x() + segment.get_width(), t.get_position()[1])
            )
            t.set_ha("left")
            t.set_color("black")
            t.set_bbox(None)
            # a point and a half clear of the edge of the bar
            t.set_transform(
                ax.transData
                + ScaledTranslation(1.5 / 72, 0, fig.dpi_scale_trans)
            )
            moved.setdefault(t.get_position()[0], []).append(t)

        for texts in moved.values():
            __spread(ax, texts, renderer)


def __spread(ax: Axes, texts: list, renderer) -> None:
    r"""Spaces texts that are centred on their heights beside one bar, so
    that neighbours are at least their height apart, pushing upwards, and
    keeps the group inside the axes."""

    to_display = ax.transData.transform
    rows = sorted(
        (
            (
                to_display(t.get_position())[1],
                t.get_window_extent(renderer).height,
                t,
            )
            for t in texts
        ),
        key=lambda r: r[0],
    )
    ys = [y for y, *_ in rows]

    for i in range(1, len(rows)):
        # a tenth of the height as a gap between neighbours
        least = (rows[i - 1][1] + rows[i][1]) / 2 * 1.1
        ys[i] = max(ys[i], ys[i - 1] + least)

    # back inside the axes: down from the top, then up from the bottom
    box = ax.get_window_extent()
    shift = min(0.0, box.y1 - rows[-1][1] / 2 - ys[-1])
    shift = max(shift, box.y0 + rows[0][1] / 2 - ys[0])
    back = ax.transData.inverted().transform

    for y, (_, _, t) in zip(ys, rows):
        x = t.get_position()[0]
        t.set_y(back((to_display((x, 0))[0], y + shift))[1])


def lens_area(r1: float, r2: float, d: float) -> float:
    r"""Returns the area that two circles share.

    :param float r1: Radius of the first circle.
    :param float r2: Radius of the second circle.
    :param float d: Distance between the centres.

    :returns float: The shared area.
    """

    from math import acos, pi, sin

    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return pi * min(r1, r2) ** 2

    a1 = acos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1))
    a2 = acos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))

    return r1 * r1 * (a1 - sin(2 * a1) / 2) + r2 * r2 * (a2 - sin(2 * a2) / 2)


def polar(r: float, t: float) -> tuple[float, float]:
    r"""Returns the point at a radius and an angle, the angle in degrees
    clockwise from twelve o'clock, as every angle of a pie or a ring here.

    :param float r: The radius.
    :param float t: The angle.

    :returns tuple[float, float]: ``x`` and ``y``.
    """

    from math import cos, radians, sin

    return r * sin(radians(t)), r * cos(radians(t))


def wedge(
    ax: Axes,
    r0: float,
    r1: float,
    t0: float,
    t1: float,
    fill: tuple[str, str] = WHITE,
    gap: tuple[float, float] = (0.0, 0.0),
) -> Wedge:
    r"""Draws a part of a pie or of a ring round the origin.

    :param Axes ax: The axes.
    :param float r0: Inner radius.
    :param float r1: Outer radius.
    :param float t0: Angle at which the part starts (see :py:func:`polar`).
    :param float t1: Angle at which the part ends.
    :param tuple[str, str] fill: Face colour and hatch. Default:
        :py:data:`WHITE`.
    :param tuple[float, float] gap: Degrees left clear at the start and at
        the end. Default: ``(0.0, 0.0)``.

    :returns Wedge: The part.
    """

    from matplotlib.patches import Wedge

    face, hatch = fill

    return __thicken(
        ax.add_patch(
            Wedge(
                (0, 0),
                r1,
                90 - t1 + gap[1],
                90 - t0 - gap[0],
                width=r1 - r0,
                facecolor=face,
                hatch=hatch,
                joinstyle="round",
                **EDGE,
            )
        )
    )


def label(
    ax: Axes, text: str, r: float, t: float, scale: float, size: float
) -> None:
    r"""Writes the lines of a text, centred on a point of a pie or a ring.

    :param Axes ax: The axes.
    :param str text: The text, its lines split by ``\n``.
    :param float r: Radius of the point.
    :param float t: Angle of the point (see :py:func:`polar`).
    :param float scale: Data units per point.
    :param float size: Size of the text, in points.
    """

    x, y = polar(r, t)
    lines = text.split("\n")
    step = (size + 1) * scale

    for k, line in enumerate(lines):
        dy = ((len(lines) - 1) / 2 - k) * step
        outline_text(
            ax, line, (x, y + dy), scale, centre_height=True, size=size
        )


def ring(
    data: dict,
    figsize: tuple[float, float],
    amount: Callable[[float], str],
    keys: dict[str, str],
    caption: str,
) -> Figure:
    r"""Returns the chart of the training set and the protocols: a disc
    split into training and evaluation, a band of equal protocol slices
    round evaluation's edge inside the disc (the protocols share clips, so
    they are no parts of one whole), and a detached outer ring that splits
    training, and each protocol's gallery and probe, by environment.

    :param dict data: ``training`` and ``evaluation`` as {environment:
        value}, ``protocols`` as [(name, {environment: value}), ...], and
        ``sides`` as {name: (gallery {environment: value}, probe {...})}.
    :param tuple[float, float] figsize: Width and height, in inches.
    :param Callable[[float], str] amount: Writes a value as text.
    :param dict[str, str] keys: Label in the key of each environment shown
        (of ``indoor``, ``both`` and ``outdoor``).
    :param str caption: The caption under the chart.

    :returns Figure: The chart.
    """

    from matplotlib import rc_context

    width, height = figsize
    top = 1.06
    # a 20 pt strip under the chart for the key and the caption; the chart
    # is as wide as the figure if that is narrower
    scale = max(2 * top / (72 * height - 20), 2 * top / (72 * width))
    bottom = top - 72 * height * scale
    # the labels grow with the chart, 1.5 times their one-cell size in four
    # cells
    grow = 1.5 * 2 * top / (72 * size(2, 2)[1] - 20) / scale

    train = sum(data["training"].values())
    test = sum(data["evaluation"].values())
    total = train + test
    t_split = 360 * train / total
    r_band, r_disc, r_ring, r_out = 0.5, 0.74, 0.8, 1.0
    r_split = (r_ring + r_out) / 2

    # thin hatch lines keep the narrow parts readable
    with rc_context({"hatch.linewidth": 0.3}):
        fig, ax = canvas(figsize, scale, (bottom, top))

        def segment(r0, r1, t0, t1, fill=WHITE):
            # an empty slice would wrap into a full ring
            if t1 - t0 <= 0:
                return
            wedge(ax, r0, r1, t0, t1, fill)

        def shares(values, a0, a1, r0, r1):
            n = sum(values.values())
            t = a0
            for name, fill in _ENVIRONMENTS.items():
                t1 = t + (a1 - a0) * values.get(name, 0) / n
                segment(r0, r1, t, t1, fill)
                t = t1

        # the disc: training whole, evaluation with a band of protocols
        segment(0, r_disc, 0, t_split)
        segment(0, r_band, t_split, 360)
        step = (360 - t_split) / len(data["protocols"])
        groups = [("Training", data["training"], 0.0, t_split)]

        for k, (name, values) in enumerate(data["protocols"]):
            t0 = t_split + k * step
            segment(r_band, r_disc, t0, t0 + step)
            text = f"{name}\n{amount(sum(values.values()))}"
            r = (r_band + r_disc) / 2
            label(ax, text, r, t0 + step / 2, scale, grow * 3.0)
            groups.append((name, values, t0, t0 + step))

        text = f"Training\n{amount(train)} ({100 * train / total:.1f}%)"
        label(ax, text, r_disc * 0.45, t_split / 2, scale, grow * 4.0)
        text = f"Evaluation\n{amount(test)} ({100 * test / total:.1f}%)"
        label(ax, text, r_band * 0.5, (t_split + 360) / 2, scale, grow * 3.0)

        # the outer ring, one detached group per slice: training split by
        # environment; a protocol split into gallery and probe, each of
        # them split by environment further out
        for name, values, t0, t1 in groups:
            a0, a1 = t0 + 1.2, t1 - 1.2
            if name == "Training":
                shares(values, a0, a1, r_ring, r_out)
                continue
            gallery, probe = data["sides"][name]
            n_gallery, n_probe = sum(gallery.values()), sum(probe.values())
            tg = a0 + (a1 - a0) * n_gallery / (n_gallery + n_probe)
            segment(r_ring, r_split - 0.01, a0, tg, _SIDES["Gallery"])
            segment(r_ring, r_split - 0.01, tg, a1, _SIDES["Probe"])
            shares(gallery, a0, tg, r_split + 0.01, r_out)
            shares(probe, tg, a1, r_split + 0.01, r_out)

        fills = {
            keys[name]: fill
            for name, fill in _ENVIRONMENTS.items()
            if name in keys
        } | _SIDES
        # all keys in one row, between the chart and the caption
        legend(
            ax,
            fills,
            linewidth=0.4,
            loc="lower center",
            bbox_to_anchor=(0, bottom + 11 * scale),
            bbox_transform=ax.transData,
            ncol=len(fills),
            fontsize=6,
            handletextpad=0.4,
            columnspacing=1.0,
            borderaxespad=0.0,
        )
        outline_text(ax, caption, (0, bottom + 2.8 * scale), scale)

    return fig
