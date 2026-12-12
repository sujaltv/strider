#!/usr/bin/env python3

from __future__ import annotations

from typing import TYPE_CHECKING, final

from .charts import (
    bars,
    beside_short_segments,
    divide,
    ended,
    join,
    label,
    legend,
    lens_area,
    mark_median,
    mirror,
    phase_bars,
    polar,
    ring,
    stacked,
    wedge,
)
from .style import (
    ABOVE,
    BLACK,
    EDGE,
    FAINT,
    WHITE,
    canvas,
    fit,
    outline_text,
    subplots,
    thousands,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from matplotlib.figure import Figure
    from pandas import DataFrame, Series

    from .data import Data

_MIN_FRAMES = 15
r"""The frames of the longest segment below which a clip is empty; the
default of ``strider evaluate --min-frames``."""

PLOTS = {
    "cameras-per-subject": (1, 1),
    "clip-length": (1, 1),
    "clips-per-subject": (1, 1),
    "distance": (1, 2),
    "elevation": (1, 1),
    "frame-rate": (1, 1),
    "frame-size": (1, 1),
    "height-by-distance": (1, 1),
    "indoor-outdoor": (1, 1),
    "protocol-1": (1, 2),
    "protocol-2": (1, 1),
    "protocol-3": (1, 1),
    "protocol-4": (1, 4),
    "protocol-splits": (2, 2),
    "protocol-subjects": (2, 2),
    "protocol-tracklet": (2, 2),
    "subject-count": (1, 1),
    "subject-height": (1, 1),
}
r"""Every plot and the cells (rows and columns) that it spans by default.
The plot ``NAME`` is drawn by ``Statistics.NAME`` (with underscores) into
``stats-NAME.EXTENSION``."""

_INDOOR_VIEWS = {"G351": "Camera 1", "G698": "Camera 2", "G262": "Camera 2"}
r"""The two indoor views: G351 films at an angle in both phases; G698
(phase 1) and G262 (phase 2) film frontoparallel."""


@final
class Statistics:
    r"""The plots of the statistics of the dataset, one static method per
    plot. Every plot takes the same two arguments and returns its figure.

    :param Data data: The dataset.
    :param tuple[float, float] size: Width and height, in inches.

    :returns Figure: The plot.
    """

    @staticmethod
    def __distances(manifest: DataFrame) -> tuple[Series, list[str]]:
        r"""Returns the distance group of every clip (``Indoor``, or the
        distance in whole metres), and the groups in order: indoor, then
        near to far."""

        groups = (
            manifest.distance.round()
            .astype(int)
            .astype(str)
            .where(manifest.environment == "outdoor", "Indoor")
        )

        return groups, ["Indoor"] + sorted(set(groups) - {"Indoor"}, key=int)

    @staticmethod
    def __km(name: str) -> str:
        r"""Returns the name of a distance group under a bar; ``1k`` for
        1,000 m, to keep it narrow."""

        return "1k" if name == "1000" else name

    @staticmethod
    def __phases(
        groups: Series, phase: Series, names: list[str]
    ) -> list[list[int]]:
        r"""Returns the clips of every group, of phase 1 and of phase 2."""

        counts = groups.groupby([groups, phase]).size()

        return [[counts.get((n, p), 0) for n in names] for p in (1, 2)]

    @staticmethod
    def __name(key: str) -> str:
        r"""Returns the number of a protocol (`e.g.`, ``1.1``) from its key
        (``protocol_1_1``)."""

        return key.removeprefix("protocol_").replace("_", ".")

    @staticmethod
    def __sides(
        data: Data, key: str, sides: tuple[str, ...]
    ) -> list[DataFrame]:
        r"""Returns the manifest's rows of some sides (``enrolment``,
        ``probe`` or ``training``) of a protocol."""

        return [data.manifest.loc[data.protocols[key][s]] for s in sides]

    @staticmethod
    def __hours(data: Data, clips: DataFrame) -> float:
        r"""Returns the tracklet hours of some clips."""

        return data.hours.reindex(clips.index).sum()

    @staticmethod
    def __where(clips: DataFrame) -> dict[str, int]:
        r"""Returns the subjects of some clips by where they were filmed:
        ``indoor`` or ``outdoor`` only, or ``both``."""

        seen = clips.groupby("subject_id").environment.agg(set)

        return (
            seen.map(lambda s: "both" if len(s) > 1 else next(iter(s)))
            .value_counts()
            .to_dict()
        )

    @staticmethod
    def __protocols(data: Data, count: Callable[[DataFrame], dict]) -> dict:
        r"""Returns a quantity of the training set, of evaluation (every clip
        of any protocol), of every protocol, and of every protocol's gallery
        and probe, for :py:func:`ring`.

        :param Data data: The dataset.
        :param Callable[[DataFrame], dict] count: Returns the quantity of
            some clips by environment, given their manifest rows.
        """

        protocols, sides, pool = [], {}, set()

        for key, parts in data.protocols.items():
            name = Statistics.__name(key)
            clips = sorted(set(parts["enrolment"]) | set(parts["probe"]))
            pool |= set(clips)
            protocols.append((name, count(data.manifest.loc[clips])))
            sides[name] = tuple(
                count(data.manifest.loc[parts[s]])
                for s in ("enrolment", "probe")
            )

        # every protocol shares one training set
        first = next(iter(data.protocols.values()))

        return {
            "training": count(
                data.manifest.loc[sorted(set(first["training"]))]
            ),
            "evaluation": count(data.manifest.loc[sorted(pool)]),
            "protocols": protocols,
            "sides": sides,
        }

    @staticmethod
    def cameras_per_subject(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns the subjects by the number of cameras that filmed them,
        the median marked."""

        from numpy import arange, median

        n = data.manifest.groupby("subject_id").camera.nunique()
        counts = n.value_counts()
        xs = arange(n.min(), n.max() + 1)

        fig, ax = subplots(size)
        ax.bar(xs, [counts.get(x, 0) for x in xs], width=0.8, color="black")
        value = median(n)
        mark_median(ax, value, f"median\n{value:.0f}")
        ax.set_xticks(xs[xs % 2 == 0])
        ax.set_xlim(xs[0] - 0.7, xs[-1] + 0.7)
        ax.set_xlabel("Cameras per subject")
        ax.set_ylabel("Subjects")

        return fig

    @staticmethod
    def clip_length(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns the clips by length on a log scale, the median marked."""

        from matplotlib.ticker import FuncFormatter
        from numpy import arange, ceil, floor, linspace, log10, median

        seconds = data.videos.seconds.to_numpy()
        # a log scale only where the lengths span a decade or more
        log = seconds.max() >= 10 * seconds.min()
        if log:
            # ten bins a decade, so that a few very short clips widen the
            # axis but not the bins
            ends = (
                floor(10 * log10(seconds.min())),
                ceil(10 * log10(seconds.max())),
            )
            bins = 10 ** (arange(ends[0], ends[1] + 1) / 10)
        else:
            bins = linspace(seconds.min(), seconds.max(), 26)

        fig, ax = subplots(size)
        ax.hist(
            seconds,
            bins=bins,
            color="black",
            edgecolor="white",
            linewidth=0.3,
        )
        if log:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        value = median(seconds)
        mark_median(ax, value, f"median\n{value:.0f} s")
        ax.yaxis.set_major_formatter(FuncFormatter(thousands))
        ax.set_xlabel("Clip length (s)")
        ax.set_ylabel("Clips")

        return fig

    @staticmethod
    def clips_per_subject(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns the subjects by their number of clips, in steps of 10,
        with the count on each bar."""

        from numpy import arange, histogram

        step = 10
        n = data.manifest.subject_id.value_counts().to_numpy()
        edges = arange(0, n.max() + step, step)
        counts, _ = histogram(n, bins=edges)

        fig, ax = subplots(size)
        ax.bar(
            edges[:-1],
            counts,
            width=step,
            align="edge",
            color="black",
            edgecolor="white",
            linewidth=0.3,
        )
        for x, v in zip(edges[:-1], counts):
            y = v + counts.max() * 0.02
            ax.text(x + step / 2, y, f"{v}", fontsize=5, **ABOVE)
        ax.set_xticks(edges[::2])
        ax.set_xlim(0, edges[-1])
        ax.set_ylim(0, counts.max() * 1.12)
        ax.set_xlabel("Clips per subject")
        ax.set_ylabel("Subjects")

        return fig

    @staticmethod
    def distance(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns the clips by camera distance, phase 1 under phase 2, the
        count above each bar."""

        groups, names = Statistics.__distances(data.manifest)
        phases = Statistics.__phases(groups, data.manifest.phase, names)

        fig, ax = subplots(size)
        phase_bars(
            ax, [Statistics.__km(n) for n in names], phases, 0.015, 0.1, 5
        )
        ax.set_xlabel("Camera distance (m)")

        return fig

    @staticmethod
    def elevation(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns the clips by camera elevation, phase 1 under phase 2, the
        count above each bar. A camera under one degree up counts as on the
        ground."""

        manifest = data.manifest
        outdoor = manifest.environment == "outdoor"
        raised = outdoor & (manifest.elevation >= 1)
        groups = (
            manifest.elevation.map(lambda a: f"{a:g}°")
            .where(raised, "Ground")
            .where(outdoor, "Indoor")
        )
        angles = sorted(manifest.elevation[raised].unique())
        names = ["Indoor", "Ground"] + [f"{a:g}°" for a in angles]
        phases = Statistics.__phases(groups, manifest.phase, names)

        fig, ax = subplots(size)
        phase_bars(ax, names, phases, 0.02, 0.12, 4.5)
        ax.set_xlabel("Camera elevation")

        return fig

    @staticmethod
    def frame_rate(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns the clips by frame rate, in steps of 0.1 fps. The rate is
        the frames of the video over its length: the nominal rate in a
        header is at times a guess far from it (`e.g.`, 100 or 59.94 fps
        for videos of about 30 fps)."""

        counts = data.rate.round(1).value_counts().sort_index()
        items = [(f"{r:g}", int(v)) for r, v in counts.items()]

        fig, ax = subplots(size)
        bars(ax, items, [BLACK] * len(items), fontsize=4.5)
        ax.set_xlabel("Frame rate (fps)")

        return fig

    @staticmethod
    def frame_size(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns the clips by frame size, the most common first, the count
        on each bar.

        :raises ValueError: Raises an error if there are more frame sizes
            than fills.
        """

        videos = data.videos
        sizes = videos.width.astype(str) + "x" + videos.height.astype(str)
        items = [(k, int(v)) for k, v in sizes.value_counts().items()]
        fills = [
            BLACK,
            ("white", "////"),
            ("white", "...."),
            ("white", "xxx"),
            WHITE,
        ]
        if len(items) > len(fills):
            raise ValueError(
                f"{len(items)} frame sizes, but only {len(fills)} fills."
            )

        fig, ax = subplots(size)
        bars(ax, items, fills)
        ax.set_xlabel("Frame size")

        return fig

    @staticmethod
    def height_by_distance(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns the height of the subject's box in every frame by camera
        distance, as boxes from the 25th to the 75th percentile and whiskers
        from the 5th to the 95th."""

        from numpy import arange, concatenate

        groups, names = Statistics.__distances(data.manifest)
        heights = [
            concatenate([data.heights[i] for i in groups.index[groups == n]])
            for n in names
        ]
        line = {"color": "black", "linewidth": 0.5}

        fig, ax = subplots(size)
        ax.boxplot(
            heights,
            positions=arange(len(names)),
            widths=0.6,
            whis=(5, 95),
            showfliers=False,
            patch_artist=True,
            boxprops={"facecolor": "white"} | EDGE,
            medianprops={"color": "black", "linewidth": 0.9},
            whiskerprops=line,
            capprops=line,
        )
        ax.set_xticks(
            arange(len(names)),
            [Statistics.__km(n) for n in names],
            rotation=90,
            fontsize=4.5,
        )
        ax.tick_params(axis="x", length=0, pad=1.5)
        ax.set_xlim(-0.6, len(names) - 0.4)
        ax.set_ylim(0, None)
        ax.set_xlabel("Camera distance (m)")
        ax.set_ylabel("Subject box height (px)")

        return fig

    @staticmethod
    def indoor_outdoor(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns the clips as a two-tier pie: indoor and outdoor as an
        inner disc, and round it a ring that splits indoor by view and
        outdoor by site, with gaps between the tiers and, in the ring,
        between the environments. Slices run clockwise from twelve o'clock.

        :raises ValueError: Raises an error if an indoor camera has no view.
        """

        manifest = data.manifest
        indoor = manifest[manifest.environment == "indoor"]
        outdoor = manifest[manifest.environment == "outdoor"]
        if unknown := set(indoor.camera) - set(_INDOOR_VIEWS):
            raise ValueError(
                f"Indoor cameras {sorted(unknown)} have no view; the views "
                f"are those of {sorted(_INDOOR_VIEWS)}."
            )
        views = indoor.camera.map(_INDOOR_VIEWS).value_counts().sort_index()
        sites = outdoor.site.value_counts().sort_index()
        groups = [
            ("Indoor", list(views.items())),
            ("Outdoor", [(f"Site {k[-1]}", v) for k, v in sites.items()]),
        ]
        total = len(manifest)

        top = 1.06
        bottom = -top - 0.3
        scale, limits = fit(size, top, bottom)
        fig, ax = canvas(size, scale, limits)
        r_in, r_ring = 0.47, 1.0
        gap_r, gap_t = 0.03, 1.5

        def outside(text, t):
            # a short leader from the edge of the ring, then the text
            x0, y0 = polar(r_ring, t)
            x1, y1 = polar(r_ring + 0.1, t)
            right = x1 >= 0
            x2 = x1 + (0.08 if right else -0.08)
            ax.plot([x0, x1, x2], [y0, y1, y1], color="black", linewidth=0.4)
            outline_text(
                ax,
                text,
                (x2 + (0.03 if right else -0.03), y1),
                scale,
                centre_height=True,
                size=3.6,
                align="left" if right else "right",
            )

        t = 0.0
        for name, parts in groups:
            n = sum(v for _, v in parts)
            t0, t1 = t, t + 360 * n / total
            # the inner pie stays whole; only the ring is split apart
            wedge(ax, 0, r_in, t0, t1)
            text = f"{name}\n{n:,}\n({100 * n / total:.1f}%)"
            label(ax, text, r_in * 0.5, (t0 + t1) / 2, scale, 4.0)
            for j, (part, v) in enumerate(parts):
                p0, p1 = t, t + 360 * v / total
                t = p1
                # the ring parts only where indoor meets outdoor
                gap = (
                    gap_t / 2 if j == 0 else 0.0,
                    gap_t / 2 if j == len(parts) - 1 else 0.0,
                )
                wedge(ax, r_in + gap_r, r_ring, p0, p1, gap=gap)
                share = f"({100 * v / total:.1f}%)"
                mid = (p0 + p1) / 2
                # names fit inside parts wider than about 25 degrees
                if p1 - p0 > 25:
                    text = f"{part}\n{v:,}\n{share}"
                    label(
                        ax, text, (r_in + gap_r + r_ring) / 2, mid, scale, 3.6
                    )
                else:
                    outside(f"{part} {v:,} {share}", mid)

        outline_text(ax, "Number of videos", (0, bottom + 2.8 * scale), scale)

        return fig

    @staticmethod
    def protocol_1(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns P1.1 and P1.2 side by side, the galleries together and the
        probes together: subjects filmed indoors only or in both
        environments, and hanging from the same baseline, the tracklet hours
        indoors and outdoors. The training set stands faint at the left.

        :raises ValueError: Raises an error if a subject is filmed only
            outdoors, which the plot has no part for.
        """

        both = ("white", "." * 8)

        def counts(key, sides):
            clips = Statistics.__sides(data, key, sides)
            where = [Statistics.__where(c) for c in clips]
            if any("outdoor" in w for w in where):
                raise ValueError(
                    f"A subject of {key} is filmed only outdoors; the plot "
                    "has parts only for indoors and both."
                )
            subjects = [
                [w.get(e, 0) for w in where] for e in ("indoor", "both")
            ]
            hours = [
                [
                    Statistics.__hours(data, c[c.environment == e])
                    for c in clips
                ]
                for e in ("indoor", "outdoor")
            ]
            return subjects, hours

        # training, gallery and probe an equal step apart; the two
        # protocols' columns of a side together
        step, pair = 1.1, 0.36
        sides = [("Training", 0), ("Gallery", step), ("Probe", 2 * step)]
        groups = [
            (key, name, [step + dx, 2 * step + dx])
            for key, name, dx in (
                ("protocol_1_1", "P1.1\n(indoor)", -pair / 2),
                ("protocol_1_2", "P1.2\n(all)", pair / 2),
            )
        ]

        fig, ax, bx = mirror(size)
        # the training set, shared by every protocol, for scale; faint, yet
        # with counts that still read
        subjects, hours = counts("protocol_1_2", ("training",))
        tops = stacked(ax, [0], [WHITE, both], subjects, "d", 0.22, FAINT)
        stacked(bx, [0], [WHITE, BLACK], hours, ".0f", 0.22, FAINT)
        divide((ax, bx), step / 2, ":")

        for key, _, xs in groups:
            subjects, hours = counts(key, ("enrolment", "probe"))
            tops += stacked(ax, xs, [WHITE, both], subjects, "d", 0.22)
            stacked(bx, xs, [WHITE, BLACK], hours, ".0f", 0.22)

        ax.set_ylim(0, max(tops) * 1.05)
        bx.set_ylim(0, bx.get_ylim()[1])
        ax.set_ylabel("Subjects")
        bx.set_ylabel("Hours")
        # room on the right for the key
        ax.set_xlim(-0.35, 3.35)
        legend(
            ax,
            {"Indoor": WHITE, "Outdoor": BLACK, "Both": both},
            borderaxespad=0.2,
        )
        bx.set_xticks(
            [0, *(x for *_, g in groups for x in g)],
            ["", *(name for _, name, g in groups for _ in g)],
        )
        for name, x in sides:
            bx.annotate(
                name,
                (x, 0),
                xycoords=("data", "axes fraction"),
                xytext=(0, -20),
                textcoords="offset points",
                ha="center",
                va="top",
            )

        join(fig, ax, bx)
        beside_short_segments(fig, (ax, bx))

        return fig

    @staticmethod
    def protocol_2(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns P2's tracklet hours of the gallery (phase 1) and of the
        probe (phase 2), indoor under outdoor, and hanging from the same
        baseline, faint, the training set's hours in each phase.

        :raises ValueError: Raises an error if the gallery is not all of
            phase 1 or the probe not all of phase 2.
        """

        gallery, probe, training = Statistics.__sides(
            data, "protocol_2", ("enrolment", "probe", "training")
        )
        if not ((gallery.phase == 1).all() and (probe.phase == 2).all()):
            raise ValueError(
                "P2's gallery must be of phase 1 and its probe of phase 2."
            )

        def hours(clips, environment):
            return Statistics.__hours(
                data, clips[clips.environment == environment]
            )

        places = ("indoor", "outdoor")
        fills = [WHITE, BLACK]
        top = [[hours(c, e) for c in (gallery, probe)] for e in places]
        below = [
            [hours(training[training.phase == p], e) for p in (1, 2)]
            for e in places
        ]

        fig, ax, bx = mirror(size, labelsize=5)
        xs = [0, 1]
        tops = stacked(ax, xs, fills, top, ".1f", 0.45)
        lows = stacked(bx, xs, fills, below, ".1f", 0.45, FAINT)
        ax.set_ylim(0, max(tops) * 1.15)
        bx.set_ylim(0, max(lows) * 1.15)
        divide((ax, bx), 0.5)
        ax.set_xlim(-0.5, 1.5)
        bx.set_xticks(xs, ["Phase 1", "Phase 2"])
        legend(ax, {"Indoor": WHITE, "Outdoor": BLACK}, borderaxespad=0.2)

        join(fig, ax, bx, "Tracklet hours")
        beside_short_segments(fig, (ax, bx))
        # named after the counts have moved, so that the names stay put
        for x, v, side in zip(xs, tops, ("Gallery", "Probe")):
            ax.text(x, v, side, fontsize=5, **ABOVE)

        return fig

    @staticmethod
    def protocol_3(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns P3's tracklet hours of the gallery (indoors, at 0°) and of
        the probe at each camera elevation, with the distances under each
        angle, and hanging from the same baseline, faint, the training set's
        hours at the same angles. A camera under one degree up counts as at
        0°.

        :raises ValueError: Raises an error if the gallery is not all indoors
            or a probe clip is not raised.
        """

        gallery, probe, training = Statistics.__sides(
            data, "protocol_3", ("enrolment", "probe", "training")
        )
        if not (gallery.environment == "indoor").all():
            raise ValueError("P3's gallery must be all indoors.")
        if not (probe.elevation >= 1).all():
            raise ValueError("P3's probe must be all from raised cameras.")

        angles = sorted(probe.elevation.unique())
        labels = ["0°"] + [
            f"{a:g}°\n"
            + ", ".join(
                f"{d:g}"
                for d in sorted(probe.distance[probe.elevation == a].unique())
            )
            + " m"
            for a in angles
        ]
        level = training.elevation.where(training.elevation >= 1, 0)
        top = [Statistics.__hours(data, gallery)] + [
            Statistics.__hours(data, probe[probe.elevation == a])
            for a in angles
        ]
        below = [
            Statistics.__hours(data, training[level == a])
            for a in [0, *angles]
        ]

        fig, ax, bx = mirror(size, labelsize=5)
        xs = range(len(top))
        ended(ax, xs, top, "black", max(top))
        ended(bx, xs, below, "black", max(below), hanging=True)
        # the gallery stands apart from the probe's angles
        divide((ax, bx), 0.5)
        # upright, to fit inside its bar
        ax.text(
            0,
            top[0] / 2,
            "Gallery",
            ha="center",
            va="center",
            rotation=90,
            fontsize=5,
            color="white",
        )
        bx.set_xticks(list(xs), labels)

        join(fig, ax, bx, "Tracklet hours")

        return fig

    @staticmethod
    def protocol_4(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns P4.1 to P4.4 in tracklet hours by camera distance: the
        gallery (P4.1's) and the probe (that of any of the four), each
        protocol's nearest distance marked, and hanging from the same
        baseline, faint, the training set's hours."""

        keys = [k for k in data.protocols if k.startswith("protocol_4_")]
        manifest = data.manifest

        def hours(ids):
            clips = manifest.loc[sorted(ids)]
            h = data.hours.reindex(clips.index)
            return h.groupby(clips.distance.round()).sum()

        probe = set().union(*(data.protocols[k]["probe"] for k in keys))
        gallery = hours(data.protocols[keys[0]]["enrolment"])
        probe = hours(probe)
        training = hours(data.protocols[keys[0]]["training"])
        ds = sorted(
            set(gallery.index) | set(probe.index) | set(training.index)
        )

        def columns(h):
            xs = [i for i, d in enumerate(ds) if d in h.index]
            return xs, [h[ds[i]] for i in xs]

        fig, ax, bx = mirror(size)
        peak = max(gallery.max(), probe.max())
        ended(ax, *columns(gallery), "black", peak)
        ended(ax, *columns(probe), "white", peak)
        ended(bx, *columns(training), "black", training.max(), hanging=True)

        # a line just left of the nearest distance of each protocol's probe,
        # through both halves
        for key in keys:
            nearest = manifest.loc[data.protocols[key]["probe"]].distance.min()
            i = next(i for i, d in enumerate(ds) if d >= round(nearest))
            divide((ax, bx), i - 0.5)
            ax.text(
                i - 0.45,
                1.0,
                f"P{Statistics.__name(key)}",
                transform=ax.get_xaxis_transform(),
                ha="left",
                va="top",
                fontsize=5,
            )

        bx.set_xticks(range(len(ds)), [f"{d:,.0f}" for d in ds])
        # room on the right for the key
        ax.set_xlim(-0.6, len(ds) + 0.3)
        bx.set_xlabel("Camera distance (m)")
        legend(ax, {"Gallery": BLACK, "Probe": WHITE})

        join(fig, ax, bx, "Tracklet hours")

        return fig

    @staticmethod
    def protocol_splits(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns the clips of the training set and of the protocols, by
        environment, as a ring (see :py:func:`ring`)."""

        def count(clips):
            return clips.environment.value_counts().to_dict()

        return ring(
            Statistics.__protocols(data, count),
            size,
            lambda v: f"{v:,}",
            {"indoor": "Indoor", "outdoor": "Outdoor"},
            "Number of videos",
        )

    @staticmethod
    def protocol_subjects(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns the subjects of the training set and of the protocols, by
        where they were filmed (indoors only, outdoors only or both), as a
        ring (see :py:func:`ring`)."""

        return ring(
            Statistics.__protocols(data, Statistics.__where),
            size,
            lambda v: f"{v:,}",
            {
                "indoor": "Indoor only",
                "both": "Both",
                "outdoor": "Outdoor only",
            },
            "Number of subjects",
        )

    @staticmethod
    def protocol_tracklet(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns the tracklet hours of the training set and of the
        protocols, by environment, as a ring (see :py:func:`ring`)."""

        def count(clips):
            hours = data.hours.reindex(clips.index)
            return hours.groupby(clips.environment).sum().to_dict()

        return ring(
            Statistics.__protocols(data, count),
            size,
            lambda v: f"{v:,.1f} h",
            {"indoor": "Indoor", "outdoor": "Outdoor"},
            "Tracklet duration (hours)",
        )

    @staticmethod
    def subject_count(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns the subjects by the phases of their clips, as two circles
        whose areas and overlap follow the counts."""

        from math import pi, sqrt

        from matplotlib.patches import Circle

        phases = data.manifest.groupby("subject_id").phase.agg(frozenset)
        counts = phases.value_counts()
        only1, only2, both = (
            int(counts.get(frozenset(p), 0)) for p in ({1}, {2}, {1, 2})
        )

        top = 1.24
        bottom = -top - 0.3
        scale, limits = fit(size, top, bottom)
        fig, ax = canvas(size, scale, limits)

        # phase 1's circle sets the size; the areas follow the counts
        r1 = 0.92
        unit = pi * r1 * r1 / (only1 + both)
        r2 = sqrt((only2 + both) * unit / pi)
        # the distance of the centres that gives the shared area, by halving
        lo, hi = abs(r1 - r2), r1 + r2
        for _ in range(60):
            d = (lo + hi) / 2
            lo, hi = (d, hi) if lens_area(r1, r2, d) > both * unit else (lo, d)

        # centred across, and upright between the caption and the names
        x1 = -(r1 + d + r2) / 2 + r1
        x2 = x1 + d
        y = ((top - 0.25) + (bottom + 0.38)) / 2 - 0.07
        for x, r in ((x1, r1), (x2, r2)):
            ax.add_patch(Circle((x, y), r, facecolor="none", zorder=2, **EDGE))

        # only the overlap is filled: phase 2's disc, clipped to phase 1's;
        # the hatch takes the colour of the edge, which has no width
        overlap = Circle(
            (x2, y),
            r2,
            facecolor="none",
            edgecolor="black",
            linewidth=0,
            hatch="......",
            zorder=1,
        )
        ax.add_patch(overlap)
        overlap.set_clip_path(Circle((x1, y), r1, transform=ax.transData))

        # the counts in the middle of each region along the line of centres
        spots = (
            ((x1 - r1) + (x2 - r2)) / 2,
            ((x2 - r2) + (x1 + r1)) / 2,
            ((x1 + r1) + (x2 + r2)) / 2,
        )
        for x, v in zip(spots, (only1, both, only2)):
            outline_text(
                ax, f"{v}", (x, y), scale, centre_height=True, box=True
            )

        # both names on one baseline, just above the taller circle
        base = y + max(r1, r2) + 0.08
        for x, name in ((x1, "Phase 1"), (x2, "Phase 2")):
            outline_text(ax, name, (x, base), scale)
        # level with the axis labels of the bar charts
        outline_text(
            ax, "Number of subjects", (0, bottom + 2.8 * scale), scale
        )

        return fig

    @staticmethod
    def subject_height(data: Data, size: tuple[float, float]) -> Figure:
        r"""Returns the share of frames by the height of the subject's box,
        indoors and outdoors, in steps of 20 px, each median marked."""

        from matplotlib.ticker import MultipleLocator
        from numpy import arange, concatenate, histogram, interp
        from numpy import median as np_median

        manifest = data.manifest
        heights = {
            e: concatenate(
                [
                    data.heights[i]
                    for i in manifest.index[manifest.environment == e]
                ]
            )
            for e in ("indoor", "outdoor")
            if (manifest.environment == e).any()
        }
        bins = arange(0, max(h.max() for h in heights.values()) + 20, 20)
        centres = (bins[:-1] + bins[1:]) / 2
        # hollow circles indoors, filled squares outdoors
        markers = {
            e: {
                "marker": "o" if e == "indoor" else "s",
                "markerfacecolor": "white" if e == "indoor" else "black",
                "markersize": 2.2,
                "markeredgewidth": 0.5,
                "markeredgecolor": "black",
            }
            for e in heights
        }
        share, median = {}, {}

        fig, ax = subplots(size)
        for e, h in heights.items():
            counts, _ = histogram(h, bins=bins)
            share[e] = 100 * counts / len(h)
            median[e] = float(np_median(h))
            ax.plot(
                centres,
                share[e],
                color="black",
                linewidth=0.6,
                markevery=2,
                **markers[e],
            )

        top = max(s.max() for s in share.values())
        ax.set_xlim(0, bins[-1])
        # room above the tallest bin for the labels; the ticks stop at the
        # data
        ax.set_ylim(0, top + 0.18 * top)
        ax.yaxis.set_major_locator(MultipleLocator(2))
        ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= top])
        ax.set_xlabel("Subject box height (px)")
        ax.set_ylabel("Frames (%)")

        # each line ends above the higher curve within the width of its
        # label, which sits right of the end; no label takes part in the
        # layout, so none resizes the axes
        fig.canvas.draw()
        to_data = ax.transData.inverted()
        pad = 0.025 * bins[-1]
        dash = {"linewidth": 0.5, "linestyle": (0, (2.5, 1.5))}
        for e, x in median.items():
            foot = float(interp(x, centres, share[e]))
            name = ax.text(
                x + pad,
                0,
                f"{e.capitalize()} (median {x:.0f} px)",
                ha="left",
                va="center",
                fontsize=4.5,
            )
            name.set_in_layout(False)
            box = name.get_window_extent()
            (x0, y0), (x1, y1) = to_data.transform(
                [(box.x0, box.y0), (box.x1, box.y1)]
            )
            w, h = x1 - x0, y1 - y0
            span = (centres >= x - pad) & (centres <= x + pad + w)
            under = max(s[span].max() for s in share.values())
            # clear of the curves by a few label heights, inside the axes
            end = min(max(under, foot) + 3 * h, ax.get_ylim()[1] - 0.7 * h)
            name.set_y(end)
            # grey and behind the curves below them, to mark the median on
            # the axis without competing with the data
            ax.plot([x, x], [0, foot], color="0.65", zorder=1, **dash)
            ax.plot([x, x], [foot, end], color="black", **dash)
            ax.plot([x], [end], linestyle="none", **markers[e])

        return fig


def __protocol_counts(data: Data) -> dict[str, str]:
    r"""Returns the clips and subjects of the gallery and of the probe of
    every protocol, and the distractors (gallery subjects without a probe
    clip), by their placeholders in ``static/stats.tex``.

    :param Data data: The dataset.

    :returns dict[str, str]: The counts, with thousands separators.
    """

    from .tables import short

    subjects = data.manifest.subject_id
    values = {}

    for protocol, parts in data.protocols.items():
        name = short(protocol)
        sides = {
            "gallery": parts["enrolment"],
            "probe": parts["probe"],
        }
        found = {s: set(subjects.loc[ids]) for s, ids in sides.items()}
        counts = {
            f"{name}:{side}:{count}": n
            for side, ids in sides.items()
            for count, n in (
                ("clips", len(ids)),
                ("subjects", len(found[side])),
            )
        }
        counts[f"{name}:gallery:distractors"] = len(
            found["gallery"] - found["probe"]
        )
        values |= {key: f"{n:,}" for key, n in counts.items()}

    return values


def __split_counts(data: Data) -> dict[str, str]:
    r"""Returns the clips of the gallery and of the probe of every
    protocol, and how many of them are empty (no segment of at least
    :py:data:`_MIN_FRAMES` frames), by their placeholders in
    ``static/eval-splits.tex``.

    :param Data data: The dataset.

    :returns dict[str, str]: The counts, with thousands separators.
    """

    from .tables import short

    values = {}

    for protocol, parts in data.protocols.items():
        name = short(protocol)
        for side, ids in (
            ("gallery", parts["enrolment"]),
            ("probe", parts["probe"]),
        ):
            empty = sum(
                max(data.segments[i], default=0) < _MIN_FRAMES for i in ids
            )
            for count, n in (("clips", len(ids)), ("empty", empty)):
                values[f"{name}:{side}:{count}"] = f"{n:,}".replace(
                    ",", "{,}"
                )

    return values


def stats(
    dataset: Path,
    output: Path,
    annotations: str | None = None,
    plots: list[str] | None = None,
    cells: dict[str, tuple[int, int]] | None = None,
    extension: str = "pdf",
    refresh: bool = False,
) -> None:
    r"""This function plots the statistics of a dataset, one file per plot
    (``stats-NAME.EXTENSION``), each the size of its cells of a table across
    the text width of the paper, and writes the tables of the protocols
    (``stats.tex``) and of their empty clips (``eval-splits.tex``), from
    the templates of the same names under ``static/``. The headers of the
    videos are kept in ``stats.csv`` beside the plots, and reused while the
    clips are the same.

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

    :raises ValueError: Raises an error on an unknown plot, or if a
        template under ``static/`` and ``protocols.yaml`` differ in their
        protocols.
    """

    from ddpw.io import IO
    from matplotlib import rc_context, use

    from .data import Data
    from .style import RC, save
    from .style import size as cell_size
    from .tables import tabulate

    plots, cells = plots or list(PLOTS), cells or {}
    if unknown := (set(plots) | set(cells)) - set(PLOTS):
        raise ValueError(
            f"Unknown plots {sorted(unknown)}; the plots are {list(PLOTS)}."
        )

    # the user's configuration names an interactive backend
    use("Agg")
    data = Data(dataset, output, annotations, refresh)
    output.mkdir(parents=True, exist_ok=True)

    for name, values in (
        ("stats", __protocol_counts),
        ("eval-splits", __split_counts),
    ):
        file = output / f"{name}.tex"
        tabulate(name, values(data), file)
        IO.print(f"Wrote {file}.")

    with rc_context(RC):
        for name in plots:
            rows, columns = cells.get(name, PLOTS[name])
            draw = getattr(Statistics, name.replace("-", "_"))
            file = output / f"stats-{name}.{extension}"
            save(draw(data, cell_size(rows, columns)), file, extension)
            IO.print(f"Wrote {file}.")
