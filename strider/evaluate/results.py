#!/usr/bin/env python3

from __future__ import annotations

from typing import TYPE_CHECKING, final

from strider.stats.charts import join, legend, mirror
from strider.stats.style import EDGE, ink

from .data import DATASETS, FAMILIES, MODELS, PROTOCOLS, SUBTITLES

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from .data import Benchmark

PLOTS = {
    "benchmark-best": (2, 4),
    "dataset-difficulty": (5, 1),
    "model-profiles": (3, 3),
    "protocol-difficulty": (2, 3),
}
r"""Every plot and the cells (rows and columns) that it spans by default.
The plot ``NAME`` is drawn by ``Results.NAME`` (with underscores) into
``result-NAME.EXTENSION``."""

_RULE = {"color": "0.5", "linestyle": ":", "linewidth": 0.6}
r"""The line that splits the distance protocols (P4) from the others."""

_NAME = 4.5
r"""Size of the name of a model beside a bar or a point."""

_BELOW = {"ha": "center", "va": "top", "fontsize": 5}
r"""Alignment of a value under a hanging bar."""


@final
class Results:
    r"""The plots of the results of the models on the protocols. Every plot
    is a static method that takes the results and the size of the figure,
    and returns the figure."""

    @staticmethod
    def __markers(ax: Axes, items: dict[str, dict], **kwargs) -> None:
        r"""Draws the key of some markers, without a frame, in the top right
        corner.

        :param Axes ax: The axes.
        :param dict[str, dict] items: The style of the marker of every label,
            in order.
        :param dict kwargs: Passed to :py:meth:`matplotlib.axes.Axes.legend`.
        """

        from matplotlib.lines import Line2D

        handles = [
            Line2D([], [], linestyle="", markersize=3, label=label, **style)
            for label, style in items.items()
        ]
        shape = {"frameon": False, "loc": "upper right", "fontsize": 4.5}
        ax.legend(handles=handles, **shape | kwargs)

    @staticmethod
    def benchmark_best(data: Benchmark, size: tuple[float, float]) -> Figure:
        r"""Returns the rank-1 of the best model of every family on every
        protocol, as groups of bars, each bar named by its model."""

        from matplotlib.pyplot import subplots

        fig, ax = subplots(figsize=size, layout="constrained")
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01)
        width = 0.85 / len(FAMILIES)
        named = []

        for x, protocol in enumerate(data.protocols):
            best = data.best(protocol)
            left = x - width * (len(best) - 1) / 2
            for k, (family, (model, rank1)) in enumerate(best.items()):
                face, hatch = FAMILIES[family][0]
                bar = ax.bar(
                    left + k * width,
                    rank1,
                    width,
                    color=face,
                    hatch=hatch,
                    **EDGE,
                )[0]
                text = ax.annotate(
                    MODELS[model][0],
                    (left + k * width, rank1),
                    xytext=(0, -1.5),
                    textcoords="offset points",
                    rotation=90,
                    ha="center",
                    va="top",
                    fontsize=_NAME,
                    color=ink(face),
                    # a white box clears the hatching behind the name
                    bbox=(
                        {"fc": "white", "ec": "none", "pad": 0.3}
                        if hatch
                        else None
                    ),
                )
                named.append((bar, text))

        ax.set_xticks(
            range(len(data.protocols)),
            [f"{PROTOCOLS[p][0]}\n({PROTOCOLS[p][1]})" for p in data.protocols],
        )
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.5, len(data.protocols) - 0.5)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Rank-1 accuracy (%)")
        legend(
            ax,
            {family: fill for family, (fill, _) in FAMILIES.items()},
            ncol=len(FAMILIES),
            fontsize=5,
            borderaxespad=0.1,
        )

        # a name taller than its bar goes above it
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for bar, text in named:
            if (
                text.get_window_extent(renderer).height + 3
                > bar.get_window_extent(renderer).height
            ):
                text.set_position((0, 1.5))
                text.set_va("bottom")
                text.set_color("black")
                text.set_bbox(None)

        return fig

    @staticmethod
    def dataset_difficulty(
        data: Benchmark, size: tuple[float, float]
    ) -> Figure:
        r"""Returns, for every model, how far its published rank-1 on other
        datasets is from its rank-1 on P1.1, one row per model, the rank-1
        on P1.1 beside its name."""

        from matplotlib.font_manager import FontProperties
        from matplotlib.pyplot import subplots
        from matplotlib.textpath import TextToPath
        from matplotlib.ticker import MaxNLocator

        fig, ax = subplots(figsize=size, layout="constrained")
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01)
        ax.axvline(0, color="black", linewidth=0.8)
        rows = []

        for y, (model, (name, _)) in enumerate(MODELS.items()):
            ours = data.get(model, "protocol_1_1", "rank1")
            published = data.published.get(model, {})
            changes = {
                d: published[d] - ours
                for d in DATASETS
                if d in published and ours is not None
            }
            for change in changes.values():
                ax.plot([0, change], [y, y], color="0.6", linewidth=0.5)
            for d, change in changes.items():
                ax.plot(
                    change,
                    y,
                    linestyle="",
                    markersize=3.5,
                    zorder=3,
                    **DATASETS[d][1],
                )

            # the label on the side of zero clear of the changes; raised
            # over the row if both sides have changes
            right = bool(changes) and max(changes.values()) < 0
            raised = not right and any(c < 0 for c in changes.values())
            value = "–" if ours is None else f"{ours:.1f}"
            rows.append((y, name, value, right, raised))

        for y, name, value, right, raised in rows:
            sign, align = (1, "left") if right else (-1, "right")
            # the value by the line, the name beyond it
            gap = TextToPath().get_text_width_height_descent(
                value, FontProperties(size=5), ismath=False
            )[0]
            shift = 4 if raised else 0
            for text, offset, colour in (
                (value, 3, "black"),
                (f"· {name}" if right else f"{name} ·", 4.5 + gap, "0.45"),
            ):
                ax.annotate(
                    text,
                    (0, y),
                    xytext=(sign * offset, shift),
                    textcoords="offset points",
                    ha=align,
                    va="center",
                    fontsize=5,
                    color=colour,
                )

        ax.set_ylim(len(MODELS) - 0.4, -1.4)
        ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 4, 5, 10]))
        ax.set_yticks([])
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("Rank-1 percent point change on P1.1")
        Results.__markers(
            ax,
            {name: style for name, style in DATASETS.values()},
            loc="upper right",
            borderaxespad=0,
            handletextpad=0.2,
        )

        return fig

    @staticmethod
    def model_profiles(data: Benchmark, size: tuple[float, float]) -> Figure:
        r"""Returns rank-1, rank-5 and mAP of every model across the
        protocols, one panel per model."""

        from matplotlib.patches import Patch
        from matplotlib.pyplot import subplots

        columns = 4
        rows = -(-len(MODELS) // columns)
        fig, axes = subplots(
            rows,
            columns,
            figsize=size,
            sharex=True,
            sharey=True,
            layout="constrained",
        )
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01)
        protocols = data.protocols
        xs = range(len(protocols))
        split = sum(not p.startswith("protocol_4") for p in protocols) - 0.5

        for ax, (model, (name, family)) in zip(axes.flat, MODELS.items()):
            ax.axvline(split, **_RULE)
            ax.text(
                0.2,
                0.82,
                f"{name}\n({SUBTITLES[family]})",
                transform=ax.transAxes,
                va="top",
                fontsize=5,
            )
            found = [
                [data.get(model, p, m) for p in protocols]
                for m in ("rank1", "rank5", "mAP")
            ]
            if None in found[0]:
                continue

            rank1, rank5, mean = found
            ax.fill_between(
                xs, rank1, rank5, facecolor="none", hatch="....", linewidth=0
            )
            ax.plot(xs, rank1, color="black", linewidth=1.2)
            ax.plot(xs, mean, color="black", linewidth=0.8, linestyle="--")

        for ax in axes.flat[len(MODELS) :]:
            ax.set_visible(False)
        for ax in axes[:, 0]:
            ax.set_ylabel("Percentage")
        for ax in axes[-1]:
            ax.set_xticks(xs, [PROTOCOLS[p][0] for p in protocols], rotation=90)
        ax = axes[0, -1]
        ax.legend(
            handles=[
                Patch(facecolor="none", hatch="....", label="R1 to R5"),
                *ax.plot([], [], color="black", linewidth=1.2, label="R1"),
                *ax.plot(
                    [], [], color="black", linewidth=0.8, ls="--", label="mAP"
                ),
            ],
            frameon=False,
            loc="upper right",
            ncol=3,
            fontsize=4.5,
            handlelength=1.5,
            columnspacing=0.8,
            borderaxespad=0.1,
        )
        axes[0, 0].set_ylim(0, 100)
        axes[0, 0].set_xlim(-0.2, len(protocols) - 0.8)

        return fig

    @staticmethod
    def protocol_difficulty(
        data: Benchmark, size: tuple[float, float]
    ) -> Figure:
        r"""Returns the rank-1 of the best model of every family on every
        protocol, the best of all named, over the tracklet hours of the
        protocol's probe."""

        fig, ax, bx = mirror(size)
        protocols = data.protocols
        spread = 0.5 / len(FAMILIES)

        for x, protocol in enumerate(protocols):
            best = data.best(protocol)
            left = x - spread * (len(best) - 1) / 2
            for k, (family, (_, rank1)) in enumerate(best.items()):
                ax.plot(
                    left + k * spread,
                    rank1,
                    linestyle="",
                    markersize=3,
                    **FAMILIES[family][1],
                )
            if best:
                model, rank1 = max(best.values(), key=lambda b: b[1])
                ax.text(
                    x,
                    rank1 + 4,
                    MODELS[model][0],
                    ha="center",
                    va="bottom",
                    fontsize=_NAME,
                )

        hours = [data.hours[p] for p in protocols]
        peak = max(hours)
        bx.bar(range(len(protocols)), hours, 0.6, color="black", **EDGE)
        for x, h in enumerate(hours):
            bx.text(x, h + peak * 0.03, f"{h:.1f}", **_BELOW)

        Results.__markers(
            ax,
            {family: style for family, (_, style) in FAMILIES.items()},
            borderaxespad=0.1,
        )
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel("Rank-1 accuracy (%)")
        bx.set_ylim(0, peak * 1.25)
        bx.set_yticks(range(0, int(peak) + 1, 10))
        bx.set_ylabel("Probe tracklet hours")
        bx.set_xticks(
            range(len(protocols)),
            [f"{PROTOCOLS[p][0]}\n{PROTOCOLS[p][2]}" for p in protocols],
        )
        bx.set_xlim(-0.5, len(protocols) - 0.5)
        join(fig, ax, bx)

        return fig


def __scores(data: Benchmark) -> dict[str, str]:
    r"""Returns rank-1, rank-5 and mAP of every model on every protocol,
    to one decimal, by their placeholders in ``static/results.tex``. The
    best of every protocol and metric is in bold; a missing result is a
    dash.

    :param Benchmark data: The results.

    :returns dict[str, str]: The results, in percent.

    :raises ValueError: Raises an error if the results name a model or a
        protocol that the table has no place for.
    """

    from strider.stats.tables import short

    table = data.table
    for level, known in (("model", MODELS), ("protocol", PROTOCOLS)):
        if unknown := set(table.index.get_level_values(level)) - set(known):
            raise ValueError(
                f"{data.results} has {level}s that static/results.tex "
                f"has no place for: {sorted(unknown)}."
            )

    values = {}

    for protocol in PROTOCOLS:
        for metric in ("rank1", "rank5", "mAP"):
            found = {
                model: f"{value:.1f}"
                for model in MODELS
                if (value := data.get(model, protocol, metric)) is not None
            }
            # as printed, so that a tie in the table is a tie in bold
            best = max(found.values(), key=float, default=None)
            for model in MODELS:
                value = found.get(model, "--")
                if value == best:
                    value = rf"\textbf{{{value}}}"
                values[f"{model}:{short(protocol)}:{metric}"] = value

    return values


def plot(
    results: Path,
    dataset: Path,
    output: Path,
    annotations: str | None = None,
    plots: list[str] | None = None,
    cells: dict[str, tuple[int, int]] | None = None,
    extension: str = "pdf",
    refresh: bool = False,
) -> None:
    r"""This function plots the results of the models on the protocols, one
    file per plot (``result-NAME.EXTENSION``), each the size of its cells
    of a table across the text width of the paper, and writes the table of
    the results (``results.tex``, from ``static/results.tex``). The
    headers of the videos, for the hours of the probes, are kept in
    ``stats.csv`` beside the plots, and reused while the clips are the
    same.

    :param Path results: The results of every model (``results.csv`` of
        the root of the models, which ``strider evaluate`` writes).
    :param Path dataset: Root of the flat structure or of the shards.
    :param Path output: Where the plots go.
    :param str | None annotations: Version of the annotations; the latest
        if ``None``. Default: ``None``.
    :param list[str] | None plots: Names of the plots (keys of
        :py:data:`PLOTS`); all if ``None``. Default: ``None``.
    :param dict[str, tuple[int, int]] | None cells: Rows and columns of
        cells of some plots, in place of those of :py:data:`PLOTS`. Default:
        ``None``.
    :param str extension: ``pdf``, ``png`` or ``jpeg``. Default: ``"pdf"``.
    :param bool refresh: Whether to read the headers of the videos again.
        Default: ``False``.

    :raises ValueError: Raises an error on an unknown plot, or if
        ``static/results.tex`` and the results differ in their models or
        protocols.
    :raises FileNotFoundError: Raises an error if ``results`` is missing.
    """

    from ddpw.io import IO
    from matplotlib import rc_context, use

    from strider.stats.style import RC, save
    from strider.stats.style import size as cell_size
    from strider.stats.tables import tabulate

    from .data import Benchmark

    plots, cells = plots or list(PLOTS), cells or {}
    if unknown := (set(plots) | set(cells)) - set(PLOTS):
        raise ValueError(
            f"Unknown plots {sorted(unknown)}; the plots are {list(PLOTS)}."
        )

    # the user's configuration names an interactive backend
    use("Agg")
    data = Benchmark(results, dataset, output, annotations, refresh)
    output.mkdir(parents=True, exist_ok=True)

    file = output / "results.tex"
    tabulate("results", __scores(data), file)
    IO.print(f"Wrote {file}.")

    with rc_context(RC):
        for name in plots:
            rows, columns = cells.get(name, PLOTS[name])
            draw = getattr(Results, name.replace("-", "_"))
            file = output / f"result-{name}.{extension}"
            save(draw(data, cell_size(rows, columns)), file, extension)
            IO.print(f"Wrote {file}.")
