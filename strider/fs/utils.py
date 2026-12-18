#!/usr/bin/env python3

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path
    from typing import BinaryIO

    from ddpw import Platform


@contextmanager
def atomic(path: Path) -> Iterator[Path]:
    r"""This context manager makes writing a file atomic: it yields a
    temporary sibling to write to, and moves the sibling to ``path`` only if
    the body finishes. A killed run thus never leaves a torn file.

    .. admonition:: Examples
        :class: tip

        .. code:: python

            with atomic(Path("meta.json")) as tmp:
                tmp.write_text("{}")

    :param Path path: The file to write.

    :returns Iterator[Path]: The temporary sibling.
    """

    from os import replace

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")

    yield tmp
    replace(tmp, path)


def share(work: list, global_rank: int, platform: Platform) -> list:
    r"""Returns the share of the work that falls to a rank.

    :param list work: All the work, in the same order on every rank.
    :param int global_rank: Global rank of the device.
    :param Platform platform: Platform-related configurations.

    :returns list: Every ``world_size``-th item, starting at ``global_rank``.
    """

    from ddpw import Device

    match platform.device:
        case Device.GPU | Device.SLURM:
            return work[global_rank :: platform.world_size]
        case _:
            # a CPU or an MPS platform runs as one process, whatever the
            # world size
            return work


def reader(root: Path) -> Callable[[Path, str, str, str], BinaryIO]:
    r"""Returns what opens a file of a clip in a root, given the root, the
    kind, the version and the key.

    :param Path root: Root of the shards or of the flat structure.

    :returns Callable[[Path, str, str, str], BinaryIO]: The reader of the
        shards if the root holds ``data/index.csv``, else that of the flat
        structure.
    """

    from . import flat, shards

    if (root / "data" / "index.csv").is_file():
        return shards.read

    return flat.read
