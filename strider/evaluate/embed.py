#!/usr/bin/env python3

from __future__ import annotations

from typing import TYPE_CHECKING

from strider.fs.utils import atomic

if TYPE_CHECKING:
    from pathlib import Path

    from ddpw import Platform


class _Collate:
    r"""OpenGait's collation of a batch of one segment, seeded by the
    segment, so that a model that samples frames at random embeds a segment
    the same way on every run. It returns the segment with the batch."""

    def __init__(self, label_set: list[str], sampler: dict):
        r"""
        :param list[str] label_set: The subjects of the dataset.
        :param dict sampler: ``evaluator_cfg.sampler`` of the config.
        """

        from opengait.data.collate_fn import CollateFn

        self.collate = CollateFn(label_set, sampler)

    def __call__(self, batch: list) -> tuple[str, list]:
        import random
        from zlib import crc32

        from numpy.random import seed

        subject, kind, segment, _ = batch[0][1]
        key = f"{subject}/{kind}/{segment}"
        random.seed(crc32(key.encode()))
        seed(crc32(key.encode()))

        return key, self.collate(batch)


def __meta(
    root: Path, config: dict, dataset: Path, source: Path, parts: dict
) -> dict:
    r"""Returns what an evaluation of a model depends on: the checkpoint,
    the dataset, the protocols, the evaluator and the segments. Embeddings
    made under another are not reused."""

    from hashlib import sha256
    from json import loads
    from pathlib import Path

    stage = loads((root / "card.json").read_text())["stages"][-1]
    evaluator = config["evaluator_cfg"]

    return {
        "checkpoint": {
            "file": Path(stage["checkpoint"]["file"]).name,
            "sha256": stage["checkpoint"]["sha256"],
        },
        "dataset_meta_sha256": sha256(
            (dataset / "meta.json").read_bytes()
        ).hexdigest(),
        "protocols_sha256": sha256(
            (source / "protocols.yaml").read_bytes()
        ).hexdigest(),
        "evaluator": {
            "sampler": evaluator["sampler"],
            "transform": evaluator["transform"],
            "metric": evaluator.get("metric", "euc"),
            "enable_float16": evaluator["enable_float16"],
        },
        "min_frames": parts["MIN_FRAMES"],
        "subjects": parts["SUBJECTS"],
    }


def __config(
    root: Path,
    stage: dict,
    folder: Path,
    dataset: Path,
    derived: Path,
    weights: Path,
    workers: int,
    world_size: int,
) -> dict:
    r"""Returns the config of a trained model for its evaluation: the
    config that it was trained with, its paths pointed at this run's, and
    its evaluator set to read the segments of evaluation one at a time."""

    from yaml import safe_load

    config = safe_load((root / "config.yaml").read_text())
    data, evaluator = config["data_cfg"], config["evaluator_cfg"]

    data["dataset_root"] = str(dataset)
    data["derived_root"] = str(derived)
    data["dataset_partition"] = str(folder / "partition.json")
    data["num_workers"] = workers
    config["model_cfg"].update(
        {
            key: str(weights / file)
            for key, file in stage.get("weights", {}).items()
        }
    )
    # the checkpoint is loaded here, not by OpenGait
    evaluator["restore_hint"] = 0
    # OpenGait's test loader is built, though not used, and needs a batch
    # that divides by the world size
    evaluator["sampler"]["type"] = "InferenceSampler"
    evaluator["sampler"]["batch_size"] = world_size

    return config


def __embed(
    model: str,
    root: Path,
    folder: Path,
    dataset: Path,
    source: Path,
    derived: Path,
    weights: Path,
    configs: Path,
    min_frames: int,
    subjects: int | None,
    workers: int,
    refresh: bool,
    global_rank: int,
    platform: Platform,
) -> None:
    r"""This function embeds the segments of evaluation with a trained
    model, scores them on every protocol, and, for a full evaluation, fills
    the model card. See :py:func:`evaluate`."""

    from json import dumps, loads
    from shutil import rmtree

    from ddpw.io import IO
    from numpy import save
    from opengait.modeling import models
    from opengait.utils import get_msg_mgr
    from torch import inference_mode, load
    from torch.amp import autocast
    from torch.cuda import empty_cache
    from torch.distributed import barrier
    from torch.utils.data import DataLoader
    from yaml import safe_dump

    from strider.fs.utils import share
    from strider.train.derive import missing
    from strider.train.models import model as get_model

    from .score import fill, score, table
    from .segments import segments

    spec = get_model(model, configs)
    stage = spec["stages"][-1]
    settings = {"MIN_FRAMES": min_frames, "SUBJECTS": subjects}
    file = folder / "partition.json"

    if (
        not refresh
        and file.exists()
        and {k: loads(file.read_text())[k] for k in settings} != settings
    ):
        raise ValueError(
            f"{file} was made with other --min-frames or --subjects. Pass "
            "--refresh to embed again."
        )
    barrier()

    if global_rank == 0:
        if refresh:
            rmtree(folder, ignore_errors=True)
        if not file.exists():
            with atomic(file) as tmp:
                parts = segments(dataset, source, min_frames, subjects)
                tmp.write_text(dumps(parts | settings) + "\n")
    barrier()

    parts = loads(file.read_text())
    store = spec.get("store")
    if store is not None and (
        gaps := missing(store, parts["TEST_SEQS"], derived)
    ):
        raise RuntimeError(
            f"The store {derived / store} lacks {gaps} segments of "
            f"evaluation. Write them first: strider evaluate --model {model} "
            f"--prepare --dataset {dataset} --source {source} --derived "
            f"{derived}" + (f" --subjects {subjects}" if subjects else "")
        )

    config = __config(
        root,
        stage,
        folder,
        dataset,
        derived,
        weights,
        workers,
        platform.world_size,
    )
    meta = __meta(root, config, dataset, source, parts)
    checkpoint = root / "checkpoints" / meta["checkpoint"]["file"]
    previous = folder / "meta.json"
    if previous.exists() and loads(previous.read_text()) != meta:
        raise ValueError(
            f"{folder} holds embeddings of another checkpoint, dataset or "
            "evaluator. Pass --refresh to embed again."
        )
    barrier()

    if global_rank == 0:
        with atomic(folder / "meta.json") as tmp:
            tmp.write_text(dumps(meta, indent=2) + "\n")
        with atomic(folder / "config.yaml") as tmp:
            tmp.write_text(safe_dump(config, sort_keys=False))
        manager = get_msg_mgr()
        # OpenGait logs on rank 0 only, and needs its logger there
        if not hasattr(manager, "logger"):
            manager.init_logger(str(folder), False)

    net = getattr(models, config["model_cfg"]["model"])(config, False)
    state = load(checkpoint, map_location="cpu", weights_only=True)
    net.load_state_dict(
        state["model"],
        strict=config["evaluator_cfg"].get("restore_ckpt_strict", True),
    )
    net.eval()

    data = net.test_loader.dataset
    embeddings = folder / "embeddings"
    todo = [
        i
        for i in share(list(range(len(data))), global_rank, platform)
        if not embeddings.joinpath(*data.seqs_info[i][:3])
        .with_suffix(".npy")
        .exists()
    ]
    evaluator = config["evaluator_cfg"]
    loader = DataLoader(
        data,
        batch_sampler=[[i] for i in todo],
        collate_fn=_Collate(data.label_set, evaluator["sampler"]),
        num_workers=workers,
    )

    for count, (key, batch) in enumerate(loader, 1):
        with (
            inference_mode(),
            autocast("cuda", enabled=evaluator["enable_float16"]),
        ):
            out = net.forward(net.inputs_pretreament(batch))["inference_feat"]
        if "embeddings" not in out:
            raise KeyError(f"{model} gives no embeddings at inference.")

        target = embeddings.joinpath(*key.split("/")).with_suffix(".npy")
        with atomic(target) as tmp, tmp.open("wb") as fh:
            save(
                fh,
                out["embeddings"][0].float().cpu().numpy(),
                allow_pickle=False,
            )

        if count % 500 == 0 or count == len(todo):
            IO.print(f"[{model}] [Rank {global_rank}] {count}/{len(todo)}.")

    del loader, net
    empty_cache()
    barrier()

    if global_rank == 0:
        results = score(folder, source, meta["evaluator"]["metric"])
        if subjects is None:
            fill(root, folder, results, meta, platform)
            table(folder.parent)
        IO.print(f"[{model}] Evaluated: {folder / 'results.csv'}.")
        IO.print(results.to_string(index=False))
    barrier()


def describe(configs: Path, output: Path) -> str:
    r"""Returns a table of the models: whether each is trained, and its
    rank-1 on every protocol if it is evaluated.

    :param Path configs: Directory of the model configs.
    :param Path output: Root of the trained models.

    :returns str: The table, one model per line.
    """

    from json import loads

    from strider.train.models import models

    lines = []

    for name in models(configs):
        card = output / name / "card.json"
        if not card.exists():
            lines.append(f"\r • {name}: not trained")
            continue

        found = loads(card.read_text()).get("evaluation")
        if not found:
            lines.append(f"\r • {name}: trained; not evaluated")
            continue

        ranks = ", ".join(
            f"{protocol.removeprefix('protocol_').replace('_', '.')} "
            f"{row['rank1']:.2f}"
            for protocol, row in found["protocols"].items()
        )
        lines.append(f"\r • {name}: evaluated; rank-1 (%) {ranks}")

    return "\n".join(lines)


def evaluate(
    models: list[str],
    dataset: Path,
    source: Path,
    output: Path,
    results: Path,
    derived: Path,
    weights: Path,
    configs: Path,
    min_frames: int = 15,
    subjects: int | None = None,
    workers: int = 2,
    refresh: bool = False,
    **kwargs,
) -> None:
    r"""This function evaluates trained models on every protocol. It is the
    target of a rank; the ranks share the segments.

    A model embeds every segment of the clips of enrolment and probe; a
    clip's embedding is the mean of those of its segments (see
    :py:func:`strider.evaluate.segments.segments`). Enrolment is the
    gallery. The embeddings and the results go in ``results/MODEL``; the
    results also go in the model card, and in ``results/results.csv`` with
    those of the other models.

    Resumable: a segment whose embedding exists is not embedded again,
    unless ``refresh``.

    :param list[str] models: The models (files ``configs/MODEL.yaml``).
    :param Path dataset: Root of the OpenGait format.
    :param Path source: Root of the shards or of the flat structure.
    :param Path output: Root of the trained models.
    :param Path results: Root of the results; a model's go in
        ``results/MODEL``.
    :param Path derived: Root of the derived stores.
    :param Path weights: Directory of the pretrained weights.
    :param Path configs: Directory of the model configs.
    :param int min_frames: A clip's segments shorter than this are left
        out, unless all of them are. Default: ``15``.
    :param int | None subjects: Only the first this many evaluation
        subjects, for trials; the card and ``results/results.csv`` are then
        left alone. Default: ``None`` (all).
    :param int workers: Loader workers per rank. Default: ``2``.
    :param bool refresh: Whether to embed again rather than reuse the
        embeddings. Default: ``False``.
    :param dict kwargs: Keyword arguments that the wrapper passes to a rank
        (``global_rank``, ``local_rank`` and ``platform``, among others).

    :raises RuntimeError: Raises an error if the derived store of a model
        lacks segments of evaluation.
    :raises ValueError: Raises an error if a model's embeddings were made
        under other settings and ``refresh`` is not set.
    """

    from os import environ

    from ddpw import functional as DF
    from ddpw.io import IO
    from torch import set_default_device, set_num_threads
    from torch.cuda import set_device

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
    # a missing file fails at once rather than reach for the network
    environ["HF_HUB_OFFLINE"] = environ["TRANSFORMERS_OFFLINE"] = "1"

    for model in models:
        root = output / model
        if not (root / "card.json").exists():
            IO.print(f"{model} is not trained: {root} has no card.json.")
            continue

        __embed(
            model,
            root,
            results / model,
            dataset,
            source,
            derived,
            weights,
            configs,
            min_frames,
            subjects,
            workers,
            refresh,
            global_rank,
            platform,
        )


def prepare(
    models: list[str],
    dataset: Path,
    source: Path,
    derived: Path,
    weights: Path,
    configs: Path,
    min_frames: int = 15,
    subjects: int | None = None,
    **kwargs,
) -> None:
    r"""This function writes the derived stores of models for the segments
    of evaluation, into the stores that training wrote (see
    :py:func:`strider.train.derive.prepare`). It is the target of a rank;
    the ranks share the segments.

    Resumable: a segment whose last file exists is not written again.

    :param list[str] models: The models (files ``configs/MODEL.yaml``).
    :param Path dataset: Root of the OpenGait format.
    :param Path source: Root of the shards or of the flat structure.
    :param Path derived: Root of the derived stores.
    :param Path weights: Directory of the pretrained weights.
    :param Path configs: Directory of the model configs.
    :param int min_frames: A clip's segments shorter than this are left
        out, unless all of them are. Default: ``15``.
    :param int | None subjects: Only the first this many evaluation
        subjects, for trials. Default: ``None`` (all).
    :param dict kwargs: Keyword arguments that the wrapper passes to a rank
        (``global_rank``, ``local_rank`` and ``platform``, among others).
    """

    from ddpw.io import IO

    from strider.train.derive import prepare as derive
    from strider.train.models import model as get_model

    from .segments import segments

    stores = {}
    for model in models:
        store = get_model(model, configs).get("store")
        if store is None:
            IO.print(f"{model} needs no derived store.")
        else:
            # one model per store; the store is the same for each
            stores.setdefault(store, model)

    if not stores:
        return

    seqs = segments(dataset, source, min_frames, subjects)["TEST_SEQS"]

    for model in stores.values():
        derive(
            model,
            dataset,
            source,
            derived,
            weights,
            configs,
            seqs=seqs,
            **kwargs,
        )
