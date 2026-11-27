#!/usr/bin/env python3

from __future__ import annotations

from typing import TYPE_CHECKING

from . import flat, shards
from .utils import atomic, share

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import BinaryIO

    from numpy import ndarray
    from torch import Tensor
    from torchcodec.decoders import VideoDecoder

_FILES = {
    "0-bbox.npy": "float32 (T, 9): the rows of the bbox store",
    "1-silhouettes.npy": "uint8 (T, 64, 44): the silhouette, cut to the "
    "person, scaled to a height of 64 and centred, as OpenGait pretreats it",
    "2-parts.npy": "uint8 (T, 64, 44): the part classes, cut as the "
    "silhouette is",
    "3-pose2d.npy": "float32 (T, 17, 3): the keypoints of the 2d-pose store",
    "4-smpl.npy": "float32 (T, 85): trans (3), pose (72) and betas (10) of "
    "the 3d store",
    "5-oflow.npy": "float16 (T, 2, 128, 96): the flow of the optical-flow "
    "store",
    "6-frames.npy": "int64 (T, 2): the frame within the clip, and the row "
    "within the clip's files of the flat structure",
    "7-rgb.npy": "uint8 (T, 3, 256, 192): the frame, cropped to the canvas "
    "of the silhouettes store; black outside the frame",
}
r"""The files of a segment and what each holds."""

_SILHOUETTE = (64, 44)
r"""Height and width of a silhouette in the OpenGait format."""

_CANVAS = (256, 192)
r"""Height and width of the crop canvas of the annotations."""

_BATCH = 16
r"""The number of frames decoded and cropped at a time."""


def __cut(mask: Tensor, parts: Tensor) -> tuple[Tensor, Tensor]:
    r"""This function pretreats a silhouette as OpenGait does: it cuts the
    silhouette to the rows of the person, scales it to a height of 64, and
    cuts a width of 44 about the column that halves the person. The parts
    are cut alike.

    :param Tensor mask: The silhouette on the canvas, uint8 ``(256, 192)``
        of zeros and ones.
    :param Tensor parts: The part classes on the canvas, uint8
        ``(256, 192)``.

    :returns tuple[Tensor, Tensor]: The silhouette (0 to 255) and the parts,
        each uint8 ``(64, 44)``; all zeros if the silhouette is empty.
    """

    from torch import searchsorted, uint8, zeros
    from torch.nn.functional import interpolate, pad

    height, width = _SILHOUETTE
    rows = mask.any(1).nonzero()[:, 0]

    if len(rows) == 0:
        empty = zeros(_SILHOUETTE, dtype=uint8, device="cpu")
        return empty, empty

    top, bottom = rows[0], rows[-1] + 1
    size = (height, max(1, round(_CANVAS[1] * height / int(bottom - top))))

    mask = interpolate(
        mask[None, None, top:bottom] * 255.0, size=size, mode="bilinear"
    )[0, 0]
    # of the nearest pixel, so that the parts agree with the silhouette
    parts = interpolate(
        parts[None, None, top:bottom].float(), size=size, mode="nearest-exact"
    )[0, 0]

    # the column at which half of the silhouette lies to the left
    mass = mask.sum(0).cumsum(0)
    left = int(searchsorted(mass, mass[-1] / 2))

    # padded by half a width, so that the cut starts at that very column
    mask = pad(mask, (width // 2, width // 2))[:, left : left + width]
    parts = pad(parts, (width // 2, width // 2))[:, left : left + width]

    return mask.round().to(uint8), parts.to(uint8)


def __crop(video: VideoDecoder, frames: list[int], canvas: Tensor) -> Tensor:
    r"""This function crops frames of a recording to their canvases, sampled
    as the annotations were: bilinearly, with the corners of the crop on the
    corners of the canvas.

    :param VideoDecoder video: The recording.
    :param list[int] frames: The frames to crop.
    :param Tensor canvas: ``x1, y1, x2, y2`` of the canvas of every frame, in
        pixels of the frame, float32 ``(n, 4)``.

    :returns Tensor: The crops, uint8 ``(n, 3, 256, 192)``.
    """

    from torch import uint8, zeros
    from torch.nn.functional import affine_grid, grid_sample

    images = video.get_frames_at(frames).data.float()
    n, _, height, width = images.shape
    x1, y1, x2, y2 = canvas.unbind(1)

    # maps the corners of the crop to the corners of the canvas
    theta = zeros((n, 2, 3), device="cpu")
    theta[:, 0, 0] = (x2 - x1) / (width - 1)
    theta[:, 0, 2] = (x1 + x2) / (width - 1) - 1
    theta[:, 1, 1] = (y2 - y1) / (height - 1)
    theta[:, 1, 2] = (y1 + y2) / (height - 1) - 1

    grid = affine_grid(theta, (n, 3, *_CANVAS), align_corners=True)
    crops = grid_sample(images, grid, align_corners=True)

    return crops.round().clamp(0, 255).to(uint8)


def __save(file: Path, array: ndarray) -> None:
    r"""Writes an array to a ``.npy`` file atomically."""

    from numpy import ascontiguousarray, save

    with atomic(file) as tmp, tmp.open("wb") as fh:
        save(fh, ascontiguousarray(array), allow_pickle=False)


def __clip(read: Callable[[str], BinaryIO], dst: Path, clip: str) -> None:
    r"""This function writes the segments of a clip, one directory each. A
    segment that is already complete is left alone.

    :param Callable[[str], BinaryIO] read: Opens the file of a kind of the
        clip.
    :param Path dst: The phase-clothing directory of the clip.
    :param str clip: The clip (`e.g.`, ``00204``).
    """

    from itertools import pairwise

    from numpy import (
        arange,
        concatenate,
        diff,
        flatnonzero,
        int64,
        load,
        unpackbits,
    )
    from numpy import stack as np_stack
    from torch import cat, from_numpy, stack
    from torchcodec.decoders import VideoDecoder

    bbox = load(read("bbox"), allow_pickle=False)

    # a segment is a run of rows of one tracklet (column 5)
    bounds = [0, *(flatnonzero(diff(bbox[:, 5])) + 1), len(bbox)]
    segments = {
        dst / f"{clip}-{int(bbox[start, 5]):03d}": slice(start, stop)
        for start, stop in pairwise(bounds)
    }
    # the last file of a segment marks it as complete
    segments = {
        folder: rows
        for folder, rows in segments.items()
        if not (folder / list(_FILES)[-1]).exists()
    }

    if not segments:
        return

    silhouettes = load(read("silhouettes"), allow_pickle=False)
    mask = from_numpy(
        unpackbits(silhouettes["mask"], axis=-1, count=_CANVAS[1])
    )
    canvas = from_numpy(silhouettes["canvas"])
    parts = from_numpy(load(read("parts"), allow_pickle=False)["parts"])
    pose2d = load(read("2d-pose"), allow_pickle=False)["keypoints"]
    body = load(read("3d"), allow_pickle=False)
    smpl = concatenate([body["trans"], body["pose"], body["betas"]], axis=1)
    oflow = load(read("optical-flow"), allow_pickle=False)["flow"]
    frames = np_stack([bbox[:, 0].astype(int64), arange(len(bbox))], axis=1)
    video = VideoDecoder(read("rgb"), dimension_order="NCHW", device="cpu")

    for folder, rows in segments.items():
        cuts = [__cut(m, p) for m, p in zip(mask[rows], parts[rows])]
        batches = [
            slice(start, min(start + _BATCH, rows.stop))
            for start in range(rows.start, rows.stop, _BATCH)
        ]
        rgb = cat(
            [
                __crop(video, frames[batch, 0].tolist(), canvas[batch])
                for batch in batches
            ]
        )

        arrays = (
            bbox[rows],
            stack([s for s, _ in cuts]).numpy(),
            stack([p for _, p in cuts]).numpy(),
            pose2d[rows],
            smpl[rows],
            oflow[rows],
            frames[rows],
            rgb.numpy(),
        )

        for name, array in zip(_FILES, arrays, strict=True):
            __save(folder / name, array)


def __restructure(
    src: Path,
    dst: Path,
    annotations: str,
    read: Callable[[Path, str, str, str], BinaryIO],
    **kwargs,
) -> None:
    r"""This function restructures a source into the OpenGait format. It is
    the task of a rank; the ranks share the clips among themselves.

    :param Path src: Root of the source.
    :param Path dst: Root of the OpenGait format.
    :param str annotations: Version of the annotations.
    :param Callable[[Path, str, str, str], BinaryIO] read: Opens a file of
        a clip in the source, given the root, the kind, the version and the
        key.
    :param dict kwargs: Keyword arguments that the wrapper passes to a rank.

    :raises ValueError: Raises an error if ``dst`` holds another version of
        the annotations.
    """

    from functools import partial
    from json import dumps, loads

    from ddpw.io import IO
    from torch import set_default_device

    global_rank, platform = kwargs["global_rank"], kwargs["platform"]
    # the work is on the CPU, whichever device the platform gives the rank
    set_default_device("cpu")

    meta = {
        "name": "STRIDER",
        "annotations": annotations,
        "structure": "SUBJECT/phasePHASE-clothingCLOTHING/CLIP-SEGMENT/",
        "files": _FILES,
        "sources": {
            kind: loads(
                (
                    src / flat.directory(kind, annotations) / "meta.json"
                ).read_text()
            )
            for kind in flat.KINDS
            if kind != "rgb"
        },
    }

    if (dst / "meta.json").exists():
        if loads((dst / "meta.json").read_text()) != meta:
            raise ValueError(
                f"{dst} holds another version of the annotations or of the "
                f"format than the one asked for ({annotations}). Restructure "
                "into a new directory."
            )
    elif global_rank == 0:
        with atomic(dst / "meta.json") as tmp:
            tmp.write_text(dumps(meta, indent=2) + "\n")

    manifest = flat.manifest(src)

    for key in share(list(manifest.index), global_rank, platform):
        row = manifest.loc[key]
        folder = f"phase{row.phase}-{row.clothing.replace('set', 'clothing')}"

        __clip(
            partial(read, src, version=annotations, key=key),
            dst / row.subject_id / folder,
            key.split("/")[1],
        )
        IO.print(f"[Rank {global_rank}] Restructured {key}.")


def flat2opengait(src: Path, dst: Path, annotations: str, **kwargs) -> None:
    r"""This function restructures the flat structure into the OpenGait
    format, with one version of the annotations. It is the target of a rank.

    Resumable: a segment that exists is not written again, so a run that
    stopped is resumed by running it again.

    :param Path src: Root of the flat structure.
    :param Path dst: Root of the OpenGait format.
    :param str annotations: Version of the annotations (`e.g.`, ``v0``).
    :param dict kwargs: Keyword arguments that the wrapper passes to a rank
        (``global_rank``, ``local_rank`` and ``platform``, among others).
    """

    __restructure(src, dst, annotations, flat.read, **kwargs)


def shards2opengait(src: Path, dst: Path, annotations: str, **kwargs) -> None:
    r"""This function restructures the shards into the OpenGait format, with
    one version of the annotations. It is the target of a rank, and writes
    the very files that :py:func:`flat2opengait` writes.

    Resumable: a segment that exists is not written again, so a run that
    stopped is resumed by running it again.

    :param Path src: Root of the shards.
    :param Path dst: Root of the OpenGait format.
    :param str annotations: Version of the annotations (`e.g.`, ``v0``).
    :param dict kwargs: Keyword arguments that the wrapper passes to a rank
        (``global_rank``, ``local_rank`` and ``platform``, among others).
    """

    __restructure(src, dst, annotations, shards.read, **kwargs)
