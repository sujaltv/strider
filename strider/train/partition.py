#!/usr/bin/env python3

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def __clips(source: Path) -> tuple[set[int], set[int]]:
    r"""Returns the training clips and the evaluation clips of the
    protocols.

    :param Path source: Root of the shards or of the flat structure,
        which holds ``protocols.yaml``.

    :returns tuple[set[int], set[int]]: The clips of training, and those of
        enrolment or probe in any protocol.

    :raises ValueError: Raises an error if the protocols differ in their
        training clips.
    """

    from yaml import safe_load

    protocols = safe_load((source / "protocols.yaml").read_text())
    training = {key: set(p["training"]) for key, p in protocols.items()}
    first = next(iter(training))

    if any(clips != training[first] for clips in training.values()):
        raise ValueError(
            f"The protocols of {source / 'protocols.yaml'} differ in their "
            "training clips; one model per protocol is not supported."
        )

    evaluation = {
        clip
        for p in protocols.values()
        for clip in [*p["enrolment"], *p["probe"]]
    }

    return training[first], evaluation


def partition(
    dataset: Path,
    source: Path,
    min_frames: int = 15,
    subjects: int | None = None,
) -> dict:
    r"""Returns the training partition in OpenGait's shape: the training
    subjects (``TRAIN_SET``), the evaluation subjects (``TEST_SET``) and the
    training segments (``TRAIN_SEQS``, as ``SUBJECT-TYPE-SEGMENT``), with
    the number of their frames (``FRAMES``).

    :param Path dataset: Root of the OpenGait format.
    :param Path source: Root of the shards or of the flat structure.
    :param int min_frames: Segments shorter than this are left out.
        Default: ``15``.
    :param int | None subjects: Only the first this many training subjects,
        for trials. Default: ``None`` (all).

    :returns dict: The partition.

    :raises ValueError: Raises an error if a subject is in training and in
        evaluation.
    """

    from numpy import load

    training, evaluation = __clips(source)
    train_set, test_set, seqs = set(), set(), []

    for folder in sorted(dataset.glob("*/*/*")):
        clip = int(folder.name.split("-")[0])
        subject = folder.parent.parent.name

        if clip in evaluation:
            test_set.add(subject)
        if clip not in training:
            continue

        train_set.add(subject)
        # the header alone gives the length
        length = len(load(folder / "6-frames.npy", mmap_mode="r"))
        if length >= min_frames:
            seqs.append((subject, folder.parent.name, folder.name, length))

    if train_set & test_set:
        raise ValueError(
            f"Subjects {sorted(train_set & test_set)} are in training and in "
            "evaluation."
        )

    train_set = sorted({seq[0] for seq in seqs})[:subjects]
    seqs = [seq for seq in seqs if seq[0] in set(train_set)]

    return {
        "TRAIN_SET": train_set,
        "TEST_SET": sorted(test_set),
        "TRAIN_SEQS": ["-".join(seq[:3]) for seq in seqs],
        "FRAMES": sum(seq[3] for seq in seqs),
    }


def levels(seq: str) -> tuple[str, str, str]:
    r"""Returns the subject, the type and the segment of a sequence of
    ``TRAIN_SEQS``.

    :param str seq: The sequence (`e.g.`,
        ``S001-phase1-clothing1-00204-000``).

    :returns tuple[str, str, str]: The three directory levels (`e.g.`,
        ``S001``, ``phase1-clothing1``, ``00204-000``).
    """

    subject, *kind, clip, segment = seq.split("-")

    return subject, "-".join(kind), f"{clip}-{segment}"
