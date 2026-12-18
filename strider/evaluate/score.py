#!/usr/bin/env python3

from __future__ import annotations

from typing import TYPE_CHECKING

from strider.fs.utils import atomic

if TYPE_CHECKING:
    from pathlib import Path

    from ddpw import Platform
    from numpy import ndarray
    from pandas import DataFrame
    from torch import Tensor

_COLUMNS = ["protocol", "enrolment", "probe", "probe_missing"]
r"""The columns of ``results.csv`` before the metrics: the protocol, the
clips of enrolment and of probe that are scored, and the probe clips left
out (without an embedding, or of a subject absent from enrolment)."""

_METRICS = ["rank1", "rank5", "mAP"]
r"""The metrics of ``results.csv``, in percent."""


def embeddings(
    folder: Path, parts: dict
) -> tuple[dict[int, str], dict[int, ndarray]]:
    r"""Returns the subject and the embedding of every clip: the mean of the
    embeddings of its segments (``CLIPS`` of the partition). A clip none of
    whose segments has an embedding is left out.

    :param Path folder: The directory of the evaluation, which holds
        ``embeddings/SUBJECT/TYPE/SEGMENT.npy``.
    :param dict parts: The partition (see
        :py:func:`strider.evaluate.segments.segments`).

    :returns tuple[dict[int, str], dict[int, ndarray]]: The subject and the
        embedding, float32 ``(C, P)``, of every clip.
    """

    from numpy import load, stack

    from strider.train.partition import levels

    subjects, found = {}, {}

    for clip, seqs in parts["CLIPS"].items():
        files = [
            folder.joinpath("embeddings", subject, kind, f"{segment}.npy")
            for subject, kind, segment in map(levels, seqs)
        ]
        arrays = [
            load(file, allow_pickle=False) for file in files if file.exists()
        ]
        if not arrays:
            continue

        subjects[int(clip)] = levels(seqs[0])[0]
        found[int(clip)] = stack(arrays).mean(0)

    return subjects, found


def distance(probe: Tensor, gallery: Tensor, metric: str) -> Tensor:
    r"""Returns the distances of the probe to the gallery, averaged over the
    parts, as OpenGait measures them.

    :param Tensor probe: The probe embeddings, ``(n, C, P)``.
    :param Tensor gallery: The gallery embeddings, ``(m, C, P)``.
    :param str metric: ``euc`` (Euclidean) or ``cos`` (one less the cosine
        similarity).

    :returns Tensor: The distances, ``(n, m)``.

    :raises ValueError: Raises an error on another metric.
    """

    from torch import cdist, einsum
    from torch.nn.functional import normalize

    match metric:
        case "euc":
            return cdist(
                probe.permute(2, 0, 1), gallery.permute(2, 0, 1)
            ).mean(0)
        case "cos":
            x, y = normalize(probe, dim=1), normalize(gallery, dim=1)
            return 1 - einsum("ncp,mcp->nm", x, y) / x.shape[2]
        case _:
            raise ValueError(
                f"{metric!r} is no metric; the metrics are euc and cos."
            )


def metrics(
    distances: ndarray, probe_ids: ndarray, gallery_ids: ndarray
) -> dict[str, float]:
    r"""Returns rank-1, rank-5 and the mean average precision (over the
    whole gallery), in percent, to two decimals. Every probe's subject is
    in the gallery.

    :param ndarray distances: The distances of the probe to the gallery,
        ``(n, m)``.
    :param ndarray probe_ids: The subject of every probe, ``(n,)``.
    :param ndarray gallery_ids: The subject of every gallery clip, ``(m,)``.

    :returns dict[str, float]: ``rank1``, ``rank5`` and ``mAP``.
    """

    from numpy import arange, argsort, array, cumsum

    order = argsort(distances, axis=1, kind="stable")
    hits = gallery_ids[order] == probe_ids[:, None]
    places = arange(1, hits.shape[1] + 1)
    precision = [(cumsum(h)[h] / places[h]).mean() for h in hits]

    return {
        "rank1": round(100 * hits[:, 0].mean(), 2),
        "rank5": round(100 * hits[:, :5].any(1).mean(), 2),
        "mAP": round(100 * float(array(precision).mean()), 2),
    }


def score(folder: Path, source: Path, metric: str) -> DataFrame:
    r"""This function scores the embeddings of an evaluation on every
    protocol, enrolment as the gallery, and writes them to
    ``folder/results.csv`` atomically. A probe clip without an embedding,
    or of a subject absent from the gallery, is left out and counted in
    ``probe_missing``.

    :param Path folder: The directory of the evaluation, which holds
        ``partition.json`` and ``embeddings/``.
    :param Path source: Root of the shards or of the flat structure.
    :param str metric: ``euc`` or ``cos``.

    :returns DataFrame: The results, one protocol per row.
    """

    from json import loads

    from numpy import array, stack
    from pandas import DataFrame
    from torch import from_numpy

    from .segments import clips

    parts = loads((folder / "partition.json").read_text())
    subjects, found = embeddings(folder, parts)
    rows = []

    for key, sides in clips(source).items():
        gallery = [c for c in sides["enrolment"] if c in found]
        known = {subjects[c] for c in gallery}
        probe = [
            c for c in sides["probe"] if c in found and subjects[c] in known
        ]
        if not (gallery and probe):
            continue

        distances = distance(
            from_numpy(stack([found[c] for c in probe])),
            from_numpy(stack([found[c] for c in gallery])),
            metric,
        )
        rows.append(
            {
                "protocol": key,
                "enrolment": len(gallery),
                "probe": len(probe),
                "probe_missing": len(sides["probe"]) - len(probe),
            }
            | metrics(
                distances.numpy(),
                array([subjects[c] for c in probe]),
                array([subjects[c] for c in gallery]),
            )
        )

    table = DataFrame(rows, columns=_COLUMNS + _METRICS)
    with atomic(folder / "results.csv") as tmp:
        table.to_csv(tmp, index=False)

    return table


def fill(
    root: Path,
    folder: Path,
    table: DataFrame,
    meta: dict,
    platform: Platform,
) -> None:
    r"""This function writes the evaluation into the model card,
    ``root/card.json``, atomically.

    :param Path root: The directory of the model.
    :param Path folder: The directory of the evaluation.
    :param DataFrame table: The results (see :py:func:`score`).
    :param dict meta: ``meta.json`` of the evaluation.
    :param Platform platform: Platform-related configurations.
    """

    from datetime import datetime
    from json import dumps, loads

    from torch import cuda

    # absolute, so that the card reads the same from anywhere
    root, folder = root.absolute(), folder.absolute()
    card = loads((root / "card.json").read_text())
    parts = loads((folder / "partition.json").read_text())

    card["evaluation"] = {
        "stage": card["stages"][-1]["name"],
        "checkpoint": {
            "file": str(root / "checkpoints" / meta["checkpoint"]["file"]),
            "sha256": meta["checkpoint"]["sha256"],
        },
        "metric": meta["evaluator"]["metric"],
        "sampler": meta["evaluator"]["sampler"],
        "min_frames": meta["min_frames"],
        "segments": len(parts["TEST_SEQS"]),
        "frames": sum(parts["LENGTHS"].values()),
        "clips": len(parts["CLIPS"]),
        "embeddings": str(folder / "embeddings"),
        "results_csv": str(folder / "results.csv"),
        "protocols": {
            row["protocol"]: {k: v for k, v in row.items() if k != "protocol"}
            for row in table.to_dict("records")
        },
        "hardware": {
            "gpu": cuda.get_device_name(),
            "world_size": platform.world_size,
        },
        "evaluated": datetime.now().astimezone().isoformat(timespec="seconds"),
    }

    with atomic(root / "card.json") as tmp:
        tmp.write_text(dumps(card, indent=2, default=str) + "\n")


def table(output: Path) -> DataFrame:
    r"""This function gathers the results of every model that is evaluated
    in full (not a trial on some subjects) into ``output/results.csv``,
    atomically, with the model in a leading ``model`` column.

    :param Path output: Root of the results, which holds
        ``MODEL/results.csv`` and ``MODEL/meta.json``.

    :returns DataFrame: The results, one model and protocol per row; empty
        if no model is evaluated (and then nothing is written).
    """

    from json import loads

    from pandas import DataFrame, concat, read_csv

    tables = []

    for file in sorted(output.glob("*/results.csv")):
        meta = file.parent / "meta.json"
        if not meta.exists() or loads(meta.read_text())["subjects"]:
            continue

        found = read_csv(file)
        found.insert(0, "model", file.parent.name)
        tables.append(found)

    if not tables:
        return DataFrame(columns=["model", *_COLUMNS, *_METRICS])

    results = concat(tables, ignore_index=True)
    with atomic(output / "results.csv") as tmp:
        results.to_csv(tmp, index=False)

    return results
