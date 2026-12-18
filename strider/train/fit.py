#!/usr/bin/env python3

from __future__ import annotations

from typing import TYPE_CHECKING

from strider.fs.utils import atomic

if TYPE_CHECKING:
    from pathlib import Path

    from torch.nn import Module


def checkpoints(folder: Path) -> list[Path]:
    r"""Returns the checkpoints of a stage, oldest first.

    :param Path folder: The directory of the stage.

    :returns list[Path]: ``checkpoints/NAME-ITERATION.pt``, by iteration.
    """

    return sorted(
        (folder / "checkpoints").glob("*.pt"),
        key=lambda file: int(file.stem.rsplit("-", 1)[1]),
    )


def __save(file: Path, net: Module, seconds: float, started: str) -> None:
    r"""Writes a checkpoint atomically: the weights, the states of the
    optimiser, the scheduler and the loss scaler, the iteration, the
    training time so far, and when training started and when the checkpoint
    was saved. It holds tensors and plain values only."""

    from datetime import datetime

    from torch import save

    state = {
        "model": net.state_dict(),
        "optimizer": net.optimizer.state_dict(),
        "scheduler": net.scheduler.state_dict(),
        "iteration": net.iteration,
        "seconds": seconds,
        "started": started,
        "saved": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    if hasattr(net, "Scaler"):
        state["scaler"] = net.Scaler.state_dict()

    with atomic(file) as tmp:
        save(state, tmp)


def __prune(folder: Path, total: int) -> None:
    r"""Deletes the checkpoints of a stage but the newest two and the final
    one."""

    for file in checkpoints(folder)[:-2]:
        if int(file.stem.rsplit("-", 1)[1]) != total:
            file.unlink()


def __losses(folder: Path, rows: list[dict]) -> None:
    r"""Writes ``losses.csv`` of a stage atomically."""

    from pandas import DataFrame

    with atomic(folder / "losses.csv") as tmp:
        DataFrame(rows).to_csv(tmp, index=False)


def __stage(
    stem: str,
    folder: Path,
    config: dict,
    global_rank: int,
    local_rank: int,
) -> None:
    r"""This function trains a stage, from its newest checkpoint if it has
    one, and saves a checkpoint every ``save_iter`` iterations and at the
    last one.

    :param str stem: The name of the checkpoints (`e.g.`, ``gaitedge-rec``).
    :param Path folder: The directory of the stage.
    :param dict config: The config of the stage.
    :param int global_rank: Global rank of the device.
    :param int local_rank: Local rank of the device.
    """

    from copy import deepcopy
    from datetime import datetime
    from statistics import fmean
    from time import perf_counter

    from ddpw import functional as DF
    from ddpw.io import IO
    from opengait.modeling import models
    from pandas import read_csv
    from torch import as_tensor, load
    from torch.amp import autocast
    from torch.distributed import barrier

    trainer = config["trainer_cfg"]
    total, every = trainer["total_iter"], trainer["save_iter"]
    saved = checkpoints(folder)

    if saved and int(saved[-1].stem.rsplit("-", 1)[1]) >= total:
        return

    # a stage that resumes starts from its own checkpoint, not the
    # pretrained one
    config = deepcopy(config)
    if saved:
        config["trainer_cfg"]["restore_hint"] = 0

    net = getattr(models, config["model_cfg"]["model"])(config, training=True)
    seconds, rows = 0.0, []
    started = datetime.now().astimezone().isoformat(timespec="seconds")

    if saved:
        state = load(
            saved[-1], map_location=f"cuda:{local_rank}", weights_only=True
        )
        net.load_state_dict(state["model"])
        net.optimizer.load_state_dict(state["optimizer"])
        net.scheduler.load_state_dict(state["scheduler"])
        if "scaler" in state:
            net.Scaler.load_state_dict(state["scaler"])
        net.iteration, seconds = state["iteration"], state["seconds"]
        started = state["started"]
        # the rows after the checkpoint are trained again; a run killed
        # between its first checkpoint and its rows has none
        if (folder / "losses.csv").exists():
            rows = read_csv(folder / "losses.csv").to_dict("records")
            rows = [row for row in rows if row["iteration"] <= net.iteration]
        IO.print(f"[{stem}] Resumed from {saved[-1].name}.")

    ddp = DF.to(
        net,
        local_rank,
        find_unused_parameters=trainer.get("find_unused_parameters", False),
    )
    net = ddp.module
    if trainer.get("fix_BN"):
        net.fix_BN()

    loader, window = iter(net.train_loader), []
    begun = tick = perf_counter()

    while net.iteration < total:
        wait = perf_counter()
        inputs = next(loader)
        wait = perf_counter() - wait

        with autocast("cuda", enabled=trainer["enable_float16"]):
            features = ddp(net.inputs_pretreament(inputs))["training_feat"]
        loss, info = net.loss_aggregator(features)
        if not net.train_step(loss):
            continue

        losses = {
            key.removeprefix("scalar/"): float(as_tensor(value).float().mean())
            for key, value in info.items()
            if key.startswith("scalar/")
        }
        window.append(losses | {"wait": wait})

        # a row at every checkpoint too, so that a resumed run has its rows
        saving = net.iteration % every == 0 or net.iteration == total
        if net.iteration % trainer["log_iter"] == 0 or saving:
            spent = perf_counter() - tick
            row = {
                "iteration": net.iteration,
                "seconds_per_step": spent / len(window),
                "data_share": sum(w["wait"] for w in window) / spent,
                "learning_rate": net.optimizer.param_groups[0]["lr"],
            } | {
                key: fmean(w[key] for w in window)
                for key in window[-1]
                if key != "wait"
            }
            rows.append(row)
            window, tick = [], perf_counter()
            if global_rank == 0:
                IO.print(
                    f"[{stem}] "
                    + ", ".join(f"{k} {v:.4g}" for k, v in row.items())
                )

        if saving:
            if global_rank == 0:
                name = f"{stem}-{net.iteration:06d}.pt"
                file = folder / "checkpoints" / name
                __save(file, net, seconds + perf_counter() - begun, started)
                __losses(folder, rows)
                __prune(folder, total)
            barrier()

    del loader


def train(
    model: str,
    dataset: Path,
    source: Path,
    output: Path,
    derived: Path,
    weights: Path,
    configs: Path,
    iterations: int | None = None,
    every: int | None = None,
    min_frames: int = 15,
    subjects: int | None = None,
    workers: int = 2,
    **kwargs,
) -> None:
    r"""This function trains a model and writes its model card. It is the
    target of a rank; the ranks train in data parallel.

    Resumable: a run starts from the newest checkpoint of the model, and a
    model with a card is not trained again.

    :param str model: The model (a file ``configs/MODEL.yaml``).
    :param Path dataset: Root of the OpenGait format.
    :param Path source: Root of the shards or of the flat structure.
    :param Path output: Root of the models; the model goes in
        ``output/MODEL``.
    :param Path derived: Root of the derived stores.
    :param Path weights: Directory of the pretrained weights.
    :param Path configs: Directory of the model configs.
    :param int | None iterations: Iterations of each stage in place of the
        model's, for trials. Default: ``None``.
    :param int | None every: Iterations between checkpoints. Default:
        ``None`` (about a tenth of the run).
    :param int min_frames: Segments shorter than this are left out.
        Default: ``15``.
    :param int | None subjects: Only the first this many training subjects,
        for trials. Default: ``None`` (all).
    :param int workers: Loader workers per rank. Default: ``2``.
    :param dict kwargs: Keyword arguments that the wrapper passes to a rank
        (``global_rank``, ``local_rank`` and ``platform``, among others).

    :raises RuntimeError: Raises an error if the derived store of the model
        is incomplete.
    :raises ValueError: Raises an error if the partition of an earlier run
        was made with other settings.
    """

    from json import dumps, loads
    from os import environ

    from ddpw import functional as DF
    from ddpw.io import IO
    from opengait.utils import get_msg_mgr
    from torch import set_default_device, set_num_threads
    from torch.cuda import set_device
    from torch.distributed import barrier
    from yaml import safe_dump

    from .card import card
    from .config import resolve
    from .derive import missing
    from .models import model as get_model
    from .partition import partition

    global_rank, local_rank = kwargs["global_rank"], kwargs["local_rank"]
    platform = kwargs["platform"]

    DF.set_default_device(local_rank, platform)
    # OpenGait puts its modules on the current GPU (.cuda()) and expects
    # tensors on the CPU by default, as does transformers when it loads
    set_device(local_rank)
    set_default_device("cpu")
    # as many threads as the rank has CPUs, not as the node has
    threads = platform.n_cpus_per_node // platform.n_gpus_per_node
    set_num_threads(max(1, threads))
    # OpenGait seeds each rank differently
    DF.seed_generators(platform.seed + global_rank)
    # a missing file fails at once rather than reach for the network
    environ["HF_HUB_OFFLINE"] = environ["TRANSFORMERS_OFFLINE"] = "1"

    spec, root = get_model(model, configs), output / model
    settings = {"MIN_FRAMES": min_frames, "SUBJECTS": subjects}

    if (root / "card.json").exists():
        IO.print(f"{model} is trained: {root / 'card.json'}.")
        return

    if global_rank == 0 and not (root / "partition.json").exists():
        with atomic(root / "partition.json") as tmp:
            parts = partition(dataset, source, min_frames, subjects)
            tmp.write_text(dumps(parts | settings) + "\n")
    barrier()

    parts = loads((root / "partition.json").read_text())
    if {key: parts[key] for key in settings} != settings:
        raise ValueError(
            f"{root / 'partition.json'} was made with --min-frames "
            f"{parts['MIN_FRAMES']} and --subjects {parts['SUBJECTS']}, not "
            f"{min_frames} and {subjects}. Train into a new directory."
        )

    store = spec.get("store")
    if store is not None and (
        gaps := missing(store, parts["TRAIN_SEQS"], derived)
    ):
        raise RuntimeError(
            f"The store {derived / store} lacks {gaps} segments. Write it "
            f"first: strider train --model {model} --prepare --dataset "
            f"{dataset} --source {source} --derived {derived}"
            + (f" --subjects {subjects}" if subjects else "")
        )

    manager, done = get_msg_mgr(), {}

    for index, stage in enumerate(spec["stages"]):
        name = stage.get("name")
        folder = root / name if name else root
        stem = f"{model}-{name}" if name else model

        restore = stage.get("restore", 0)
        if isinstance(restore, list):
            restore = [str(done[n]) for n in restore]

        config = resolve(
            stage,
            len(parts["TRAIN_SET"]),
            platform.world_size,
            root / "partition.json",
            dataset,
            derived,
            weights,
            restore,
            iterations,
            every,
            workers,
        )
        config["trainer_cfg"]["save_name"] = stem

        if global_rank == 0:
            with atomic(folder / "config.yaml") as tmp:
                tmp.write_text(safe_dump(config, sort_keys=False))
            if not hasattr(manager, "logger"):
                manager.init_logger(str(root), False)
        barrier()

        __stage(stem, folder, config, global_rank, local_rank)
        done[name] = checkpoints(folder)[-1]

    if global_rank == 0:
        card(model, spec, root, dataset, source, derived, weights, platform)
        IO.print(f"{model} is trained: {root / 'card.json'}.")
    barrier()
