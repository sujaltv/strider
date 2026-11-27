#!/usr/bin/env python3

from __future__ import annotations

from functools import cache, lru_cache
from typing import TYPE_CHECKING

from .flat import KINDS, directory, locate, manifest
from .utils import atomic, share

if TYPE_CHECKING:
    from pathlib import Path
    from tarfile import TarFile
    from typing import BinaryIO


def name(kind: str, number: int) -> str:
    r"""Returns the file name of a shard.

    :param str kind: The kind (a key of :py:data:`KINDS`).
    :param int number: The shard number.

    :returns str: The file name (`e.g.`, ``bbox-000000.tar``).
    """

    return f"{kind}-{number:06d}.tar"


def member(kind: str, key: str) -> str:
    r"""Returns the name that a file of a clip carries within a shard.

    :param str kind: The kind (a key of :py:data:`KINDS`).
    :param str key: Key of the clip.

    :returns str: ``KEY.mp4`` for a recording (`e.g.`, ``S001/00204.mp4``),
        ``KEY.KIND.EXTENSION`` for an annotation (`e.g.`,
        ``S001/00204.bbox.npy``).
    """

    if kind == "rgb":
        return f"{key}.mp4"

    return f"{key}.{kind}.{KINDS[kind]}"


def plan(
    src: Path, kind: str, version: str, shard_size: float
) -> list[list[str]]:
    r"""This function assigns the clips of a kind to shards. The clips go in
    the order of their keys, and a shard is closed when the next clip would
    take it past ``shard_size``; only a shard of a single clip can thus be
    larger.

    :param Path src: Root of the flat structure.
    :param str kind: The kind (a key of :py:data:`KINDS`).
    :param str version: Version of the annotations.
    :param float shard_size: The largest size of a shard, in GB.

    :returns list[list[str]]: The keys of the clips of every shard.
    """

    shards, size = [[]], 0

    for key in manifest(src).index:
        n_bytes = locate(src, kind, version, key).stat().st_size

        if shards[-1] and size + n_bytes > shard_size * 1e9:
            shards.append([])
            size = 0

        shards[-1].append(key)
        size += n_bytes

    return shards


def __length(src: Path, kind: str, version: str, key: str) -> int:
    r"""Returns the number of frames (``T``) that a file of a clip covers."""

    file = locate(src, kind, version, key)

    match kind:
        case "rgb":
            from torchcodec.decoders import VideoDecoder

            return VideoDecoder(file).metadata.num_frames
        case "bbox":
            from numpy import load

            return len(load(file, mmap_mode="r", allow_pickle=False))
        case _:
            from numpy import load

            with load(file, allow_pickle=False) as store:
                return int(store["det_rows"])


def __index(
    src: Path, dst: Path, kind: str, version: str, shards: list[list[str]]
) -> None:
    r"""Writes ``index.csv`` of a kind (the key, the shard number and the
    number of frames of every clip), and copies its ``meta.json``."""

    from csv import writer
    from shutil import copyfile

    folder = dst / directory(kind, version)

    if kind != "rgb":
        with atomic(folder / "meta.json") as tmp:
            copyfile(src / directory(kind, version) / "meta.json", tmp)

    with atomic(folder / "index.csv") as tmp, tmp.open("w", newline="") as fh:
        rows = writer(fh)
        rows.writerow(["key", "shard", "T"])

        for number, keys in enumerate(shards):
            for key in keys:
                rows.writerow([key, number, __length(src, kind, version, key)])


def __shard(
    src: Path, dst: Path, kind: str, version: str, number: int, keys: list[str]
) -> None:
    r"""Writes one shard, the files of ``keys`` in order."""

    from tarfile import TarInfo
    from tarfile import open as t_open

    with (
        atomic(dst / directory(kind, version) / name(kind, number)) as tmp,
        t_open(tmp, "w") as tar,
    ):
        for key in keys:
            file = locate(src, kind, version, key)

            # a bare header (no owner, no time), so that the same clips
            # always give the same shard, byte for byte
            info = TarInfo(member(kind, key))
            info.size = file.stat().st_size

            with file.open("rb") as fh:
                tar.addfile(info, fh)


def flat2shards(
    src: Path, dst: Path, shard_size: float = 1.0, **kwargs
) -> None:
    r"""This function shards the flat structure: the recordings and every
    kind of every version of the annotations each become a series of
    uncompressed ``.tar`` files that hold the files of the clips unchanged.
    It is the target of a rank; the ranks share the shards among themselves,
    and the first rank also writes the indices and copies ``manifest.csv``,
    ``protocols.yaml`` and every ``meta.json``.

    Resumable: a file that exists is not written again, so a run that
    stopped is resumed by running it again with the same ``shard_size``.

    :param Path src: Root of the flat structure.
    :param Path dst: Root of the shards.
    :param float shard_size: The largest size of a shard, in GB. Default:
        ``1.0``.
    :param dict kwargs: Keyword arguments that the wrapper passes to a rank
        (``global_rank``, ``local_rank`` and ``platform``, among others).
    """

    from shutil import copyfile

    from ddpw.io import IO
    from torch import set_default_device

    global_rank, platform = kwargs["global_rank"], kwargs["platform"]
    # the work is on the CPU, whichever device the platform gives the rank
    set_default_device("cpu")

    # shapes/ sits beside the versions and is deliberately left out
    versions = sorted(p.name for p in (src / "annotations").glob("v*"))
    series = [("rgb", "")] + [
        (kind, version)
        for version in versions
        for kind in KINDS
        if kind != "rgb"
    ]
    plans = {
        (kind, version): plan(src, kind, version, shard_size)
        for kind, version in series
    }

    if global_rank == 0:
        for file in ("manifest.csv", "protocols.yaml"):
            if not (dst / file).exists():
                with atomic(dst / file) as tmp:
                    copyfile(src / file, tmp)

        for (kind, version), shards in plans.items():
            if not (dst / directory(kind, version) / "index.csv").exists():
                __index(src, dst, kind, version, shards)
                IO.print(f"[Rank {global_rank}] Indexed {kind}.")

    work = [
        (kind, version, number, keys)
        for (kind, version), shards in plans.items()
        for number, keys in enumerate(shards)
    ]

    for kind, version, number, keys in share(work, global_rank, platform):
        shard = f"{directory(kind, version)}/{name(kind, number)}"

        if not (dst / shard).exists():
            __shard(src, dst, kind, version, number, keys)
            IO.print(f"[Rank {global_rank}] Wrote {shard}.")


@cache
def __shard_of(root: Path, kind: str, version: str) -> dict[str, int]:
    r"""Returns the shard number of every clip of a kind, from its
    ``index.csv``."""

    from pandas import read_csv

    index = read_csv(
        root / directory(kind, version) / "index.csv", dtype={"key": str}
    )

    return dict(zip(index.key, index.shard))


# only a few are open at a time: the clips are read in the order of the shards
@lru_cache(maxsize=16)
def __open(path: Path) -> TarFile:
    r"""Opens a shard, and keeps it open for the clips that follow."""

    from tarfile import open as t_open

    return t_open(path)


def read(root: Path, kind: str, version: str, key: str) -> BinaryIO:
    r"""This function opens a file of a clip within the shards.

    :param Path root: Root of the shards.
    :param str kind: The kind (a key of :py:data:`KINDS`).
    :param str version: Version of the annotations.
    :param str key: Key of the clip.

    :returns BinaryIO: The file, open for reading.
    """

    number = __shard_of(root, kind, version)[key]
    shard = __open(root / directory(kind, version) / name(kind, number))
    file = shard.extractfile(member(kind, key))

    if KINDS[kind] == "npy":
        from io import BytesIO

        # NumPy cannot load a ``.npy`` straight out of a tar
        return BytesIO(file.read())

    return file
