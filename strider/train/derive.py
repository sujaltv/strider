#!/usr/bin/env python3

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from strider.fs.utils import atomic, share

if TYPE_CHECKING:
    from pathlib import Path

    from numpy import ndarray


def __stores() -> dict[str, dict[str, str]]:
    r"""Returns the derived stores of ``static/stores.json``."""

    from json import loads
    from pathlib import Path

    file = Path(__file__).resolve().parent.parent / "static/stores.json"

    return loads(file.read_text())


STORES = __stores()
r"""The derived stores, their files per segment and what each holds. The
last file of a store marks a segment as complete."""

_CHUNK = 128
r"""Frames whose heat maps are drawn at a time."""

_DENOISE = {"frames": 250, "step": 700, "batch": 32, "size": (768, 384)}
r"""Frames per segment, time step, batch and input size of the features of
DenoisingGait."""


@cache
def __heat_maps():
    r"""Returns the normalisation and the limb and joint drawings of
    OpenGait's heat-map pretreatment."""

    from importlib import import_module
    from importlib.resources import files

    from yaml import safe_load

    module = import_module("opengait.datasets.pretreatment_heatmap")
    path = files("opengait") / "configs/skeletongait/pretreatment_heatmap.yaml"
    config = safe_load(path.read_text())
    gather = module.GenerateHeatmapTransform(
        **module.replace_variables(config, config)
    ).transforms[0]

    return gather.base_transform, gather.transform_bone, gather.transform_joint


def __heatmap(folder: Path, masks) -> dict[str, ndarray]:
    r"""Returns the heat maps of a segment."""

    from numpy import concatenate, float32, float64, isfinite, load, uint8

    normalise, bone, joint = __heat_maps()
    pose = load(folder / "3-pose2d.npy").astype(float64)
    pose = normalise(pose).astype(float32)
    # a degenerate frame (no height, no hips) gives joints that are not
    # finite; they draw nothing
    pose[~isfinite(pose).all(-1)] = 0

    maps = [
        concatenate([bone(chunk.copy()), joint(chunk.copy())], axis=1)
        for chunk in (
            pose[start : start + _CHUNK]
            for start in range(0, len(pose), _CHUNK)
        )
    ]

    return {"heatmap": concatenate(maps).astype(uint8)}


def __cut(mask, image):
    r"""Cuts an image on the canvas as the silhouette on the canvas is cut:
    to the rows of the silhouette, scaled to a height of 64, and to a width
    of 44 about the column that halves the silhouette. It repeats
    ``__cut`` of :py:mod:`strider.fs.opengait`, which is private.

    :param Tensor mask: The silhouette, uint8 ``(256, 192)`` of zeros and
        ones.
    :param Tensor image: The image, float ``(C, 256, 192)``.

    :returns Tensor: The image, uint8 ``(C, 64, 44)``; zeros if the
        silhouette is empty.
    """

    from torch import searchsorted, uint8, zeros
    from torch.nn.functional import interpolate, pad

    height, width = 64, 44
    rows = mask.any(1).nonzero()[:, 0]

    if len(rows) == 0:
        return zeros((len(image), height, width), dtype=uint8, device="cpu")

    top, bottom = rows[0], rows[-1] + 1
    size = (height, max(1, round(mask.shape[1] * height / int(bottom - top))))

    mask = interpolate(
        mask[None, None, top:bottom] * 255.0, size=size, mode="bilinear"
    )[0, 0]
    image = interpolate(
        image[None, :, top:bottom], size=size, mode="bilinear"
    )[0]

    mass = mask.sum(0).cumsum(0)
    left = int(searchsorted(mass, mass[-1] / 2))
    image = pad(image, (width // 2, width // 2))[..., left : left + width]

    return image.clamp(0, 255).round().to(uint8)


def __multigait(folder: Path, masks: ndarray) -> dict[str, ndarray]:
    r"""Returns the silhouette, the parts and the flow of a segment in one
    array."""

    from numpy import concatenate, load, stack, uint8
    from torch import float32, from_numpy, tensor
    from torch.nn.functional import interpolate
    from torchvision.utils import flow_to_image

    from .data import remap

    silhouettes = load(folder / "1-silhouettes.npy")
    parts = stack([remap(p) for p in load(folder / "2-parts.npy")])
    flow = load(folder / "5-oflow.npy", mmap_mode="r")

    # one frame at a time, so that each frame is normalised by its own
    # largest motion and a long segment needs little memory
    cuts = stack(
        [
            __cut(
                from_numpy(mask),
                interpolate(
                    flow_to_image(tensor(f[None], dtype=float32)).float(),
                    size=mask.shape,
                    mode="bilinear",
                )[0],
            ).numpy()
            for mask, f in zip(masks, flow)
        ]
    )

    return {
        "multigait": concatenate(
            [silhouettes[:, None], (parts * 20)[:, None].astype(uint8), cuts],
            axis=1,
        )
    }


def __gaitedge(folder: Path, masks: ndarray) -> dict[str, ndarray]:
    r"""Returns the silhouette and the RGB of a segment, cut at the tight
    box of the silhouette."""

    from numpy import asarray, float32, load, nonzero, stack, uint8, zeros

    from .data import resize_with_padding

    rgb = load(folder / "7-rgb.npy", mmap_mode="r")
    ratios, sils, images = [], [], []

    for mask, image in zip(masks, rgb):
        rows, columns = nonzero(mask)

        if len(rows) == 0:
            ratios.append(0.5)
            sils.append(zeros((64, 64), dtype=uint8))
            images.append(zeros((3, 64, 64), dtype=uint8))
            continue

        top, bottom = rows.min(), rows.max() + 1
        left, right = columns.min(), columns.max() + 1
        image = asarray(image)[:, top:bottom, left:right].transpose(1, 2, 0)

        ratios.append((right - left) / (bottom - top))
        sils.append(
            resize_with_padding(
                mask[top:bottom, left:right] * 255, (64, 64), nearest=True
            )
        )
        images.append(resize_with_padding(image, (64, 64)).transpose(2, 0, 1))

    return {
        "ratio": asarray(ratios, dtype=float32),
        "sil": stack(sils),
        "rgb": stack(images),
    }


class Denoiser:
    r"""The VAE and the UNet of Stable Diffusion v1.5, which give the
    features of DenoisingGait in one step of denoising."""

    def __init__(self, weights: Path, device):
        r"""
        :param Path weights: The directory of Stable Diffusion v1.5.
        :param device: The device of the rank.
        """

        from diffusers import (
            AutoencoderKL,
            DDPMScheduler,
            UNet2DConditionModel,
        )
        from torch import float16, no_grad
        from transformers import CLIPTextModel, CLIPTokenizer

        self.device = device
        self.vae = AutoencoderKL.from_pretrained(
            weights / "vae", torch_dtype=float16
        ).to(device)
        self.unet = UNet2DConditionModel.from_pretrained(
            weights / "unet", torch_dtype=float16
        ).to(device)
        self.vae.eval()
        self.unet.eval()

        scheduler = DDPMScheduler.from_pretrained(weights / "scheduler")
        alpha = scheduler.alphas_cumprod[_DENOISE["step"]].item()
        self.signal, self.noise = alpha**0.5, (1 - alpha) ** 0.5

        tokeniser = CLIPTokenizer.from_pretrained(weights / "tokenizer")
        encoder = CLIPTextModel.from_pretrained(weights / "text_encoder")
        ids = tokeniser(
            [""],
            padding="max_length",
            max_length=tokeniser.model_max_length,
            return_tensors="pt",
        ).input_ids
        with no_grad():
            self.prompt = encoder(ids.to("cpu"), return_dict=False)[0]
        self.prompt = self.prompt.to(device, float16)

    def __call__(self, rgb, generator):
        r"""Returns the features of crops.

        :param Tensor rgb: The crops, uint8 ``(n, 3, 256, 128)``.
        :param Generator generator: The noise generator, on the device.

        :returns Tensor: The features, float16 ``(n, 4, 96, 48)``.
        """

        from torch import float16, full, inference_mode, randn
        from torch.nn.functional import interpolate

        with inference_mode():
            x = rgb.to(self.device, float16) / 127.5 - 1
            x = interpolate(x, size=_DENOISE["size"], mode="bilinear")
            z = self.vae.encode(x).latent_dist.mean
            z = z * self.vae.config.scaling_factor
            noise = randn(
                z.shape, generator=generator, device=z.device, dtype=z.dtype
            )
            noised = self.signal * z + self.noise * noise
            step = full((len(z),), _DENOISE["step"], device=z.device)
            predicted = self.unet(
                noised,
                step,
                encoder_hidden_states=self.prompt.expand(len(z), -1, -1),
            ).sample

            return ((noised - self.noise * predicted) / self.signal).half()


def __denoise(
    folder: Path, masks: ndarray, denoiser: Denoiser
) -> dict[str, ndarray]:
    r"""Returns the features of DenoisingGait of a segment."""

    from zlib import crc32

    from numpy import (
        asarray,
        concatenate,
        int64,
        linspace,
        load,
        stack,
        unique,
    )
    from torch import Generator, from_numpy

    from .data import box_crop

    rgb = load(folder / "7-rgb.npy", mmap_mode="r")
    boxes = load(folder / "0-bbox.npy")[:, 1:5]
    index = unique(
        linspace(0, len(rgb) - 1, min(len(rgb), _DENOISE["frames"]))
        .round()
        .astype(int64)
    )

    crops = stack([box_crop(asarray(rgb[i]), boxes[i]) for i in index])
    sils = stack(
        [
            box_crop(masks[i] * 255, boxes[i], (96, 48), nearest=True)
            for i in index
        ]
    )

    key = "/".join(folder.parts[-3:]).encode()
    generator = Generator(denoiser.device).manual_seed(crc32(key))
    batch = _DENOISE["batch"]
    features = [
        denoiser(from_numpy(crops[start : start + batch]), generator)
        .cpu()
        .numpy()
        for start in range(0, len(crops), batch)
    ]

    return {"index": index, "sil96": sils, "denoise": concatenate(features)}


def __masks(folder: Path, source: Path, annotations: str) -> ndarray:
    r"""Returns the silhouettes on the canvas of a segment, from the shards
    or the flat structure.

    :returns ndarray: uint8 ``(T, 256, 192)`` of zeros and ones.
    """

    from numpy import load, unpackbits

    from strider.fs.utils import reader

    key = f"{folder.parents[1].name}/{folder.name.split('-')[0]}"
    rows = load(folder / "6-frames.npy")[:, 1]

    with (
        reader(source)(source, "silhouettes", annotations, key) as fh,
        load(fh, allow_pickle=False) as store,
    ):
        return unpackbits(store["mask"][rows], axis=-1, count=192)


def missing(store: str, seqs: list[str], derived: Path) -> int:
    r"""Returns how many segments a derived store lacks.

    :param str store: The store (a key of :py:data:`STORES`).
    :param list[str] seqs: The segments (``TRAIN_SEQS`` or ``TEST_SEQS`` of
        a partition).
    :param Path derived: Root of the derived stores.

    :returns int: The number of segments without the last file of the
        store.
    """

    from .partition import levels

    last = f"{list(STORES[store])[-1]}.npy"

    return sum(
        not (derived / store).joinpath(*levels(seq), last).exists()
        for seq in seqs
    )


def prepare(
    model: str,
    dataset: Path,
    source: Path,
    derived: Path,
    weights: Path,
    configs: Path,
    min_frames: int = 15,
    subjects: int | None = None,
    seqs: list[str] | None = None,
    **kwargs,
) -> None:
    r"""This function writes the derived store of a model for its training
    segments, or for other segments. It is the target of a rank; the ranks
    share the segments.

    Resumable: a segment whose last file exists is not written again.

    :param str model: The model (a file ``configs/MODEL.yaml``).
    :param Path dataset: Root of the OpenGait format.
    :param Path source: Root of the shards or of the flat structure.
    :param Path derived: Root of the derived stores.
    :param Path weights: Directory of the pretrained weights.
    :param Path configs: Directory of the model configs.
    :param int min_frames: Segments shorter than this are left out.
        Default: ``15``.
    :param int | None subjects: Only the first this many training subjects,
        for trials. Default: ``None`` (all).
    :param list[str] | None seqs: The segments to write, as
        ``SUBJECT-TYPE-SEGMENT`` (`e.g.`, those of evaluation), in place of
        the training segments. Default: ``None``.
    :param dict kwargs: Keyword arguments that the wrapper passes to a rank
        (``global_rank``, ``local_rank`` and ``platform``, among others).

    :raises ValueError: Raises an error if the store holds another version
        of the annotations or other parameters.
    """

    from functools import partial
    from hashlib import sha256
    from json import dumps, loads
    from os import environ

    from ddpw.io import IO
    from numpy import save
    from torch import device, set_default_device, set_num_threads

    from .models import model as get_model
    from .partition import levels, partition

    global_rank, local_rank = kwargs["global_rank"], kwargs["local_rank"]
    platform = kwargs["platform"]
    store = get_model(model, configs).get("store")

    if store is None:
        IO.print(f"{model} needs no derived store.")
        return

    annotations = loads((dataset / "meta.json").read_text())["annotations"]
    meta = {
        "store": store,
        "files": STORES[store],
        "dataset": str(dataset.resolve()),
        "source": str(source.resolve()),
        "annotations": annotations,
        "dataset_meta_sha256": sha256(
            (dataset / "meta.json").read_bytes()
        ).hexdigest(),
    }

    # the work is on the CPU, but for the networks that Denoiser moves to
    # the rank's GPU; transformers also refuses to load under a default GPU
    set_default_device("cpu")
    # as many threads as the rank has CPUs, not as the node has
    threads = platform.n_cpus_per_node // platform.n_gpus_per_node
    set_num_threads(max(1, threads))

    match store:
        case "denoise":
            environ["HF_HUB_OFFLINE"] = "1"
            sd = weights / "stable-diffusion-v1-5"
            meta["parameters"] = _DENOISE
            meta["weights"] = {
                "stable-diffusion-v1-5": loads(
                    (weights / "meta.json").read_text()
                )["stable-diffusion-v1-5"]
            }
            work = partial(
                __denoise, denoiser=Denoiser(sd, device("cuda", local_rank))
            )
        case "heatmap":
            meta["parameters"] = {"chunk": _CHUNK}
            work = __heatmap
        case "multigait":
            work = __multigait
        case "gaitedge":
            work = __gaitedge

    root = derived / store
    if (root / "meta.json").exists():
        # through JSON, as the file was, so that a tuple equals its list;
        # where the source sits is a note, and the shards hold the very
        # files of the flat structure
        found = loads((root / "meta.json").read_text())
        if found | {"source": None} != loads(dumps(meta | {"source": None})):
            raise ValueError(
                f"{root} holds a store of other annotations or parameters. "
                "Write into a new directory."
            )
    elif global_rank == 0:
        with atomic(root / "meta.json") as tmp:
            tmp.write_text(dumps(meta, indent=2) + "\n")

    if seqs is None:
        seqs = partition(dataset, source, min_frames, subjects)["TRAIN_SEQS"]
    last = f"{list(STORES[store])[-1]}.npy"

    for seq in share(seqs, global_rank, platform):
        folder = dataset.joinpath(*levels(seq))
        out = root.joinpath(*levels(seq))
        if (out / last).exists():
            continue

        # the heat maps need no silhouette
        masks = None
        if store != "heatmap":
            masks = __masks(folder, source, annotations)

        # in the order of STORES, so that the last file is written last
        for name, array in work(folder, masks).items():
            with atomic(out / f"{name}.npy") as tmp, tmp.open("wb") as fh:
                save(fh, array, allow_pickle=False)

        IO.print(f"[Rank {global_rank}] Wrote {store} of {seq}.")
