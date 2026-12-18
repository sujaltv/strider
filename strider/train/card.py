#!/usr/bin/env python3

from __future__ import annotations

from typing import TYPE_CHECKING

from strider.fs.utils import atomic

if TYPE_CHECKING:
    from pathlib import Path

    from ddpw import Platform

_INPUTS = {
    "parts11": "2-parts remapped to the classes of Gait3D-Parsing, frame by "
    "frame as read; lower clothing takes the side of the nearest leg",
    "box-crop": "the box of 0-bbox cut from the 256x192 canvas of 7-rgb, not "
    "from the full frame, and resized with padding to 256x128; black where "
    "the canvas passes the frame",
    "box-ratio": "the width over the height of the box of 0-bbox, not "
    "clamped to the frame",
}
r"""What the computed inputs are, for the card."""


def __sha256(path: Path) -> str:
    r"""Returns the SHA-256 of a file."""

    from hashlib import file_digest

    with path.open("rb") as fh:
        return file_digest(fh, "sha256").hexdigest()


def __stage(folder: Path, stem: str) -> dict:
    r"""Returns the part of the card of a stage: its config, training and
    final checkpoint."""

    from pandas import read_csv
    from torch import load
    from yaml import safe_load

    from .fit import checkpoints

    config = safe_load((folder / "config.yaml").read_text())
    trainer = config["trainer_cfg"]
    final = checkpoints(folder)[-1]
    state = load(final, map_location="cpu", weights_only=True)
    losses = read_csv(folder / "losses.csv")

    return {
        "name": stem,
        "class": config["model_cfg"]["model"],
        "config": str(folder / "config.yaml"),
        "inputs": config["data_cfg"]["inputs"],
        "training": {
            "iterations": trainer["total_iter"],
            "batch": trainer["sampler"]["batch_size"],
            "restore": trainer["restore_hint"],
            "seconds": round(state["seconds"], 1),
            "started": state["started"],
            "ended": state["saved"],
            # the mean over the last logging window
            "losses": losses.iloc[-1].to_dict(),
            "losses_csv": str(folder / "losses.csv"),
        },
        "checkpoint": {
            "file": str(final),
            "bytes": final.stat().st_size,
            "sha256": __sha256(final),
            "parameters": sum(t.numel() for t in state["model"].values()),
        },
    }


def card(
    model: str,
    spec: dict,
    folder: Path,
    dataset: Path,
    source: Path,
    derived: Path,
    weights: Path,
    platform: Platform,
) -> dict:
    r"""This function writes the model card of a trained model,
    ``folder/card.json``, atomically, and returns it.

    :param str model: The name of the model.
    :param dict spec: The model (see :py:func:`strider.train.models.models`).
    :param Path folder: The directory of the model.
    :param Path dataset: Root of the OpenGait format.
    :param Path source: Root of the shards or of the flat structure.
    :param Path derived: Root of the derived stores.
    :param Path weights: Directory of the pretrained weights.
    :param Platform platform: Platform-related configurations.

    :returns dict: The card.
    """

    from importlib.metadata import version
    from json import dumps, loads
    from platform import python_version

    import opengait
    from torch import __version__ as torch_version
    from torch import cuda
    from torch.version import cuda as cuda_version

    from strider import version as strider_version

    # absolute, so that the card reads the same from anywhere
    folder, derived = folder.absolute(), derived.absolute()
    dataset, source = dataset.absolute(), source.absolute()
    stages = [
        __stage(
            folder / stage["name"] if "name" in stage else folder,
            f"{model}-{stage['name']}" if "name" in stage else model,
        )
        for stage in spec["stages"]
    ]
    parts = loads((folder / "partition.json").read_text())
    known = loads((weights / "meta.json").read_text())
    store = spec.get("store")

    files = [
        file
        for stage in spec["stages"]
        for file in [
            *stage.get("weights", {}).values(),
            stage.get("restore"),
        ]
        if isinstance(file, str)
    ]
    inputs = {
        i
        for stage in spec["stages"]
        for i in stage["config"]["data_cfg"]["inputs"]
    }

    notes = [
        *spec.get("notes", []),
        "batch normalisation is synchronised across GPUs in every stage",
    ]

    meta = {
        "model": {
            "name": model,
            "classes": [stage["class"] for stage in stages],
            "opengait": {
                "version": version("opengait"),
                "base": opengait.base,
            },
            "notes": notes,
        },
        "stages": stages,
        "data": {
            "dataset": str(dataset),
            "annotations": loads((dataset / "meta.json").read_text())[
                "annotations"
            ],
            "dataset_meta_sha256": __sha256(dataset / "meta.json"),
            "source": str(source),
            "protocols_sha256": __sha256(source / "protocols.yaml"),
            "training": "the training clips of protocols.yaml, which every "
            "protocol shares",
            "subjects": len(parts["TRAIN_SET"]),
            "segments": len(parts["TRAIN_SEQS"]),
            "frames": parts["FRAMES"],
            "min_frames": parts["MIN_FRAMES"],
            "partition": str(folder / "partition.json"),
            "partition_sha256": __sha256(folder / "partition.json"),
            "computed": {i: _INPUTS[i] for i in sorted(inputs & set(_INPUTS))},
            "store": None
            if store is None
            else {
                "root": str(derived / store),
                "meta_sha256": __sha256(derived / store / "meta.json"),
            },
        },
        "weights": {file: known[file] for file in files} or "none",
        "hardware": {
            "gpu": cuda.get_device_name(),
            "world_size": platform.world_size,
        },
        "software": {
            "strider": strider_version,
            "python": python_version(),
            "torch": torch_version,
            "cuda": cuda_version,
        },
        "evaluation": None,
    }

    with atomic(folder / "card.json") as tmp:
        tmp.write_text(dumps(meta, indent=2, default=str) + "\n")

    return meta
