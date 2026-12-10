#!/usr/bin/env python3

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def __set(node: dict | list, key: str, value) -> None:
    r"""Sets every ``key`` in a nested structure of dictionaries and
    lists."""

    if isinstance(node, dict):
        for k in node:
            if k == key:
                node[k] = value
            else:
                __set(node[k], key, value)
    elif isinstance(node, list):
        for item in node:
            __set(item, key, value)


def save_every(total: int) -> int:
    r"""Returns how often to save a checkpoint: about a tenth of the run, at
    most every 2,000 iterations, and a divisor of the run, so that the last
    iteration is saved.

    :param int total: Iterations of the run.

    :returns int: Iterations between checkpoints.
    """

    every = max(1, min(2000, total // 10))
    while total % every:
        every -= 1

    return every


def resolve(
    stage: dict,
    subjects: int,
    gpus: int,
    partition: Path,
    dataset: Path,
    derived: Path,
    weights: Path,
    restore: str | list[str] | int = 0,
    iterations: int | None = None,
    every: int | None = None,
    workers: int = 2,
) -> dict:
    r"""Returns the config of a stage for a run: its config with the
    paths, the number of classes, the loader workers, the length of the run
    and the checkpoints filled in.

    :param dict stage: The stage (see :py:func:`~strider.train.models.models`).
    :param int subjects: The number of training subjects.
    :param int gpus: The world size.
    :param Path partition: ``partition.json``.
    :param Path dataset: Root of the OpenGait format.
    :param Path derived: Root of the derived stores.
    :param Path weights: Directory of the pretrained weights.
    :param str | list[str] | int restore: The pretrained file (in
        ``weights``) or the checkpoints to start from, or ``0`` for none.
        Default: ``0``.
    :param int | None iterations: The length of the run in place of the
        stage's. Default: ``None``.
    :param int | None every: Iterations between checkpoints. Default:
        ``None`` (:py:func:`save_every`).
    :param int workers: Loader workers per rank. Default: ``2``.

    :returns dict: The config.

    :raises ValueError: Raises an error if the batch does not divide by
        the world size.
    :raises FileNotFoundError: Raises an error if pretrained weights are
        missing.
    """

    from copy import deepcopy
    from pathlib import Path

    config = deepcopy(stage["config"])
    data, trainer = config["data_cfg"], config["trainer_cfg"]
    total = iterations or trainer["total_iter"]

    batch = trainer["sampler"]["batch_size"]
    batch = batch[0] * batch[1] if isinstance(batch, list) else batch
    if batch % gpus:
        raise ValueError(
            f"The batch of {stage['base']} ({batch}) does not divide by the "
            f"{gpus} GPU(s)."
        )

    pretrained = {
        key: str(weights / file)
        for key, file in stage.get("weights", {}).items()
    }
    if isinstance(restore, str):
        restore = str(weights / restore)

    for file in [*pretrained.values(), restore]:
        if isinstance(file, str) and not Path(file).exists():
            raise FileNotFoundError(f"The weights {file} are missing.")

    data["dataset_root"] = str(dataset)
    data["derived_root"] = str(derived)
    data["dataset_partition"] = str(partition)
    data["num_workers"] = workers
    trainer["total_iter"] = total
    trainer["save_iter"] = every or save_every(total)
    trainer["restore_hint"] = restore
    config["model_cfg"].update(pretrained)
    __set(config["model_cfg"], "class_num", subjects)

    return config
