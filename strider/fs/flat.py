#!/usr/bin/env python3

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path
    from typing import BinaryIO

    from pandas import DataFrame

KINDS = {
    "rgb": "mp4",
    "bbox": "npy",
    "silhouettes": "npz",
    "parts": "npz",
    "2d-pose": "npz",
    "3d": "npz",
    "optical-flow": "npz",
}


def directory(kind: str, version: str) -> str:
    r"""Returns the directory of a kind, relative to the root of the flat
    structure or of the shards.

    :param str kind: The kind (a key of :py:data:`KINDS`).
    :param str version: Version of the annotations (`e.g.`, ``v0``).

    :returns str: ``data`` for the recordings, ``annotations/VERSION/KIND``
        for an annotation.
    """

    if kind == "rgb":
        return "data"

    return f"annotations/{version}/{kind}"


def manifest(root: Path) -> DataFrame:
    r"""Returns the manifest, indexed and sorted by the key of the clip.

    :param Path root: Root of the flat structure or of the shards.

    :returns DataFrame: ``manifest.csv`` with every value as a string; the
        index is ``SUBJECT/CLIP`` (`e.g.`, ``S001/00204``).
    """

    from pandas import read_csv

    table = read_csv(root / "manifest.csv", dtype=str, keep_default_na=False)
    table.index = table.subject_id + "/" + table.id.str.zfill(5)

    return table.sort_index()


def locate(root: Path, kind: str, version: str, key: str) -> Path:
    r"""Returns the path to a file of a clip in the flat structure.

    :param Path root: Root of the flat structure.
    :param str kind: The kind (a key of :py:data:`KINDS`).
    :param str version: Version of the annotations.
    :param str key: Key of the clip.

    :returns Path: Path to the file.
    """

    return root / directory(kind, version) / f"{key}.{KINDS[kind]}"


def read(root: Path, kind: str, version: str, key: str) -> BinaryIO:
    r"""This function opens a file of a clip in the flat structure.

    :param Path root: Root of the flat structure.
    :param str kind: The kind (a key of :py:data:`KINDS`).
    :param str version: Version of the annotations.
    :param str key: Key of the clip.

    :returns BinaryIO: The file, open for reading.
    """

    return locate(root, kind, version, key).open("rb")
