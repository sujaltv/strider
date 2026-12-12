#!/usr/bin/env python3

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, final

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import BinaryIO

    from numpy import ndarray
    from pandas import DataFrame, Series

_VIDEOS = ["id", "key", "width", "height", "frames", "seconds"]
r"""The columns of ``stats.csv``, the table of the video headers."""


@final
@dataclass
class Data:
    r"""Everything that the plots read from a dataset. Each source is read
    once, and only when a plot asks for it: the manifest, the protocols, the
    boxes of the subject, the segments of its tracklets and the headers of
    the videos.

    :raises FileNotFoundError: Raises an error if ``root`` holds no
        ``manifest.csv``.
    """

    root: Path
    r"""Root of the flat structure or of the shards."""

    output: Path
    r"""Where the table of the video headers (``stats.csv``) is kept."""

    annotations: str | None = None
    r"""Version of the annotations; the latest if ``None``. Default:
    ``None``."""

    refresh: bool = False
    r"""Whether to read the video headers again rather than reuse
    ``stats.csv``. Default: ``False``."""

    def __post_init__(self):
        if not (self.root / "manifest.csv").is_file():
            raise FileNotFoundError(
                f"{self.root} holds no manifest.csv, so it is neither the "
                "flat structure nor the shards (the OpenGait format carries "
                "no manifest)."
            )

    @property
    def read(self) -> Callable[[Path, str, str, str], BinaryIO]:
        r"""Opens a file of a clip, given the root, the kind, the version and
        the key: from the shards if the root holds ``data/index.csv``, else
        from the flat structure."""

        from strider.fs import flat, shards

        if (self.root / "data" / "index.csv").is_file():
            return shards.read

        return flat.read

    @property
    def version(self) -> str:
        r"""The version of the annotations: the one asked for, else the
        latest under ``annotations/``.

        :raises FileNotFoundError: Raises an error if the root holds no
            version.
        """

        if self.annotations is not None:
            return self.annotations

        versions = sorted(
            (p.name for p in (self.root / "annotations").glob("v*")),
            key=lambda v: int(v[1:]) if v[1:].isdigit() else -1,
        )

        if not versions:
            raise FileNotFoundError(
                f"{self.root / 'annotations'} holds no version of the "
                "annotations (e.g., v0)."
            )

        return versions[-1]

    @cached_property
    def manifest(self) -> DataFrame:
        r"""The manifest, indexed by ``id``, with the key of every clip
        (``SUBJECT/CLIP``) in a ``key`` column."""

        from pandas import read_csv

        table = read_csv(self.root / "manifest.csv").set_index("id")
        table["key"] = (
            table.subject_id + "/" + table.index.astype(str).str.zfill(5)
        )

        return table

    @cached_property
    def protocols(self) -> dict[str, dict[str, list[int]]]:
        r"""``protocols.yaml``: per protocol (`e.g.`, ``protocol_1_1``), the
        ids of its ``enrolment``, ``probe`` and ``training`` clips.

        :raises ValueError: Raises an error if a protocol names a clip that
            the manifest lacks.
        """

        from yaml import safe_load

        with (self.root / "protocols.yaml").open() as fh:
            protocols = safe_load(fh)

        ids = {
            i
            for sides in protocols.values()
            for s in sides.values()
            for i in s
        }
        if missing := ids - set(self.manifest.index):
            raise ValueError(
                f"protocols.yaml of {self.root} names {len(missing)} clips "
                f"that manifest.csv lacks (e.g., {min(missing)})."
            )

        return protocols

    @cached_property
    def heights(self) -> dict[int, ndarray]:
        r"""The height of the subject's box (px) in every frame that shows
        the subject, per clip id; one value per row of the bbox store."""

        from numpy import float32, load

        heights = {}
        for i, key in self.manifest.key.items():
            with self.read(self.root, "bbox", self.version, key) as fh:
                bbox = load(fh, allow_pickle=False)
            # columns 2 and 4 are the top and the bottom of the box
            heights[i] = (bbox[:, 4] - bbox[:, 2]).astype(float32)

        return heights

    @cached_property
    def segments(self) -> dict[int, list[int]]:
        r"""The frames of every segment (a run of rows of one tracklet in
        the bbox store, as the OpenGait format cuts it), per clip id of the
        gallery or the probe of any protocol."""

        from itertools import pairwise

        from numpy import diff, flatnonzero, load

        clips = {
            i
            for parts in self.protocols.values()
            for side in ("enrolment", "probe")
            for i in parts[side]
        }
        segments = {}
        for i in sorted(clips):
            key = self.manifest.key[i]
            with self.read(self.root, "bbox", self.version, key) as fh:
                bbox = load(fh, allow_pickle=False)
            # column 5 is the tracklet
            bounds = [0, *(flatnonzero(diff(bbox[:, 5])) + 1), len(bbox)]
            segments[i] = [b - a for a, b in pairwise(bounds) if b > a]

        return segments

    @cached_property
    def videos(self) -> DataFrame:
        r"""The headers of the videos, indexed by ``id``: ``width``,
        ``height``, ``frames`` and ``seconds``. They are kept in
        ``stats.csv``, written atomically, and reused while its keys are
        those of the manifest."""

        from pandas import DataFrame, read_csv

        from strider.fs.utils import atomic

        file = self.output / "stats.csv"
        keys = self.manifest.key

        if file.is_file() and not self.refresh:
            table = read_csv(file).set_index("id").sort_index()
            if table.key.equals(keys.sort_index()):
                return table

        from ddpw.io import IO
        from torchcodec.decoders import VideoDecoder

        rows = []
        for n, (i, key) in enumerate(keys.items(), 1):
            with self.read(self.root, "rgb", "", key) as fh:
                # the headers alone; an exact seek mode would scan every
                # packet
                meta = VideoDecoder(fh, seek_mode="approximate").metadata
            rows.append(
                [
                    i,
                    key,
                    meta.width,
                    meta.height,
                    meta.num_frames_from_header,
                    meta.duration_seconds_from_header,
                ]
            )
            if n % 500 == 0 or n == len(keys):
                IO.print(f"Read the headers of {n} of {len(keys)} videos.")

        table = DataFrame(rows, columns=_VIDEOS).set_index("id")
        with atomic(file) as tmp:
            table.to_csv(tmp)

        return table

    @property
    def rate(self) -> Series:
        r"""The frame rate of every video, as its frames over its length;
        the header's nominal rate can be a guess far from the real one."""

        return self.videos.frames / self.videos.seconds

    @cached_property
    def hours(self) -> Series:
        r"""The hours of the subject's tracklets in every clip: the frames
        that show the subject over the frame rate of the video."""

        from pandas import Series

        rows = Series({i: len(h) for i, h in self.heights.items()})

        return rows / self.rate.reindex(rows.index) / 3600
