#!/usr/bin/env python3

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def clips(source: Path) -> dict[str, dict[str, list[int]]]:
    r"""Returns the clips of enrolment and of probe of every protocol.

    :param Path source: Root of the shards or of the flat structure,
        which holds ``protocols.yaml``.

    :returns dict[str, dict[str, list[int]]]: Per protocol (`e.g.`,
        ``protocol_1_1``), its ``enrolment`` and ``probe`` clips, in the
        order of ``protocols.yaml``.
    """

    from yaml import safe_load

    protocols = safe_load((source / "protocols.yaml").read_text())

    return {
        key: {side: p[side] for side in ("enrolment", "probe")}
        for key, p in protocols.items()
    }


def segments(
    dataset: Path,
    source: Path,
    min_frames: int = 15,
    subjects: int | None = None,
) -> dict:
    r"""Returns the evaluation segments in OpenGait's shape: the segments to
    embed (``TEST_SEQS``, as ``SUBJECT-TYPE-SEGMENT``), the frames of each
    (``LENGTHS``), and the segments of each clip of enrolment or probe
    (``CLIPS``), whose embeddings the clip's embedding averages. A clip
    keeps its segments of at least ``min_frames`` frames, or all of them if
    none is that long.

    :param Path dataset: Root of the OpenGait format.
    :param Path source: Root of the shards or of the flat structure.
    :param int min_frames: A clip's segments shorter than this are left out,
        unless all of them are. Default: ``15``.
    :param int | None subjects: Only the first this many evaluation
        subjects, for trials. Default: ``None`` (all).

    :returns dict: The segments.
    """

    from numpy import load

    evaluation = {
        clip
        for sides in clips(source).values()
        for side in sides.values()
        for clip in side
    }
    found = []

    for folder in sorted(dataset.glob("*/*/*")):
        clip = int(folder.name.split("-")[0])
        if clip not in evaluation:
            continue

        subject = folder.parent.parent.name
        # the header alone gives the length
        length = len(load(folder / "6-frames.npy", mmap_mode="r"))
        seq = f"{subject}-{folder.parent.name}-{folder.name}"
        found.append((subject, clip, seq, length))

    chosen = set(sorted({item[0] for item in found})[:subjects])
    found = [item for item in found if item[0] in chosen]

    groups = {}
    for _, clip, seq, length in found:
        groups.setdefault(clip, []).append((seq, length))

    kept = {
        clip: [s for s, n in items if n >= min_frames] or [s for s, _ in items]
        for clip, items in groups.items()
    }
    seqs = {s for items in kept.values() for s in items}

    return {
        "TEST_SEQS": [item[2] for item in found if item[2] in seqs],
        "LENGTHS": {item[2]: item[3] for item in found if item[2] in seqs},
        "CLIPS": kept,
    }
