#!/usr/bin/env python3

from __future__ import annotations

from typing import TYPE_CHECKING

from torch.utils.data import Dataset

if TYPE_CHECKING:
    from pathlib import Path

    from numpy import ndarray

_PARTS = {
    0: 0,
    1: 2,
    2: 1,
    3: 1,
    4: 1,
    5: 9,
    6: 5,
    7: 3,
    8: 7,
    9: 9,
    10: 9,
    11: 3,
    12: 7,
    13: 11,
    14: 10,
    15: 6,
    16: 4,
    17: 8,
    18: 10,
    19: 10,
    20: 4,
    21: 8,
    22: 2,
    23: 2,
    24: 1,
    25: 1,
    26: 1,
    27: 1,
    28: 1,
}
r"""The class of Gait3D-Parsing (0 to 11) of each part class of the
annotations (0 to 28)."""

_LOWER = 13
r"""The part class of lower clothing, which takes the side of the nearest
leg or foot."""

_CANVAS = (256, 192)
r"""Height and width of the crop canvas of the annotations."""


def remap(parts: ndarray) -> ndarray:
    r"""Returns the classes of Gait3D-Parsing, which ParsingGait reads, of
    the part classes of a frame. Lower clothing takes the side (left or
    right leg) of the nearest leg or foot pixel; in a frame with no leg or
    foot, it is a dress (11).

    :param ndarray parts: The part classes, uint8 ``(H, W)``.

    :returns ndarray: The classes, uint8 ``(H, W)``.
    """

    from numpy import uint8, zeros
    from scipy.ndimage import distance_transform_edt

    lookup = zeros(29, dtype=uint8)
    lookup[list(_PARTS)] = list(_PARTS.values())
    out = lookup[parts]

    lower = parts == _LOWER
    legs = (out >= 7) & (out <= 10)
    if not (lower.any() and legs.any()):
        return out

    # left leg and left foot are the left side (7), the others the right
    side = zeros(12, dtype=uint8)
    side[[7, 9]], side[[8, 10]] = 7, 8
    _, (rows, columns) = distance_transform_edt(~legs, return_indices=True)
    out[lower] = side[out[rows[lower], columns[lower]]]

    return out


def resize_with_padding(
    image: ndarray, size: tuple[int, int], nearest: bool = False
) -> ndarray:
    r"""Returns an image scaled to a height and then padded or cut to a
    width about its centre, as OpenGait's ``pretreatment_rgb.py`` does.

    :param ndarray image: The image, uint8 ``(H, W)`` or ``(H, W, C)``.
    :param tuple[int, int] size: Height and width of the result.
    :param bool nearest: Whether to scale by the nearest pixel rather than
        bilinearly (for masks). Default: ``False``.

    :returns ndarray: The image, uint8, of the given height and width.
    """

    from cv2 import INTER_LINEAR, INTER_NEAREST, resize, setNumThreads
    from numpy import ascontiguousarray, zeros

    # one thread: the callers are loader workers or ranks, one per CPU
    setNumThreads(1)
    height, width = size
    scaled = resize(
        ascontiguousarray(image),
        (max(1, int(image.shape[1] * height / image.shape[0])), height),
        interpolation=INTER_NEAREST if nearest else INTER_LINEAR,
    )
    left = (width - scaled.shape[1]) // 2

    if left < 0:
        return ascontiguousarray(scaled[:, -left : -left + width])

    out = zeros((height, width, *image.shape[2:]), dtype=image.dtype)
    out[:, left : left + scaled.shape[1]] = scaled

    return out


def box_on_canvas(box: ndarray) -> tuple[int, int, int, int]:
    r"""Returns where a box lies on its canvas. The canvas is the box grown
    to 3:4 about its centre and scaled by 1.25 (``meta.json`` of the
    silhouettes store), so the box lies at its centre.

    :param ndarray box: ``x1, y1, x2, y2`` of the box, in frame pixels.

    :returns tuple[int, int, int, int]: The first column, first row, last
        column plus one and last row plus one of the box, in canvas pixels.
    """

    from math import ceil, floor

    width, height = box[2] - box[0], box[3] - box[1]
    canvas_width = 1.25 * max(width, 0.75 * height)
    canvas_height = canvas_width / 0.75
    # the corners of the canvas are its corner pixels
    u = (canvas_width - width) / 2 * (_CANVAS[1] - 1) / canvas_width
    v = (canvas_height - height) / 2 * (_CANVAS[0] - 1) / canvas_height

    return (
        max(0, floor(u)),
        max(0, floor(v)),
        min(_CANVAS[1], ceil(_CANVAS[1] - 1 - u) + 1),
        min(_CANVAS[0], ceil(_CANVAS[0] - 1 - v) + 1),
    )


def box_crop(
    image: ndarray,
    box: ndarray,
    size: tuple[int, int] = (256, 128),
    nearest: bool = False,
) -> ndarray:
    r"""Returns the box of a canvas image, cut and resized as OpenGait
    pretreats RGB.

    :param ndarray image: The canvas image, uint8 ``(3, 256, 192)`` or
        ``(256, 192)``.
    :param ndarray box: ``x1, y1, x2, y2`` of the box, in frame pixels.
    :param tuple[int, int] size: Height and width of the result. Default:
        ``(256, 128)``.
    :param bool nearest: Whether to scale by the nearest pixel (for
        masks). Default: ``False``.

    :returns ndarray: The crop, uint8 ``(3, *size)`` or ``size``.
    """

    left, top, right, bottom = box_on_canvas(box)
    crop = image[..., top:bottom, left:right]

    if crop.ndim == 2:
        return resize_with_padding(crop, size, nearest)

    crop = resize_with_padding(crop.transpose(1, 2, 0), size)

    return crop.transpose(2, 0, 1)


class Parts11:
    r"""The classes of Gait3D-Parsing of a segment, remapped frame by frame
    from ``2-parts.npy`` as frames are read."""

    def __init__(self, folder: Path):
        r"""
        :param Path folder: The segment.
        """

        from numpy import load

        self.parts = load(folder / "2-parts.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.parts)

    def __getitem__(self, index: int) -> ndarray:
        from numpy import asarray

        return remap(asarray(self.parts[index]))


class BoxCrop:
    r"""The RGB box of a segment, cut from the canvas of ``7-rgb.npy`` at the
    box of ``0-bbox.npy`` and resized to 256x128, frame by frame as frames
    are read."""

    def __init__(self, folder: Path):
        r"""
        :param Path folder: The segment.
        """

        from numpy import load

        self.rgb = load(folder / "7-rgb.npy", mmap_mode="r")
        self.boxes = load(folder / "0-bbox.npy")[:, 1:5]

    def __len__(self) -> int:
        return len(self.rgb)

    def __getitem__(self, index: int) -> ndarray:
        from numpy import asarray

        return box_crop(asarray(self.rgb[index]), self.boxes[index])


class BoxRatio:
    r"""The width over the height of the box of each frame of a
    segment."""

    def __init__(self, folder: Path):
        r"""
        :param Path folder: The segment.
        """

        from numpy import float32, load

        boxes = load(folder / "0-bbox.npy")
        self.ratios = (
            (boxes[:, 3] - boxes[:, 1]) / (boxes[:, 4] - boxes[:, 2])
        ).astype(float32)

    def __len__(self) -> int:
        return len(self.ratios)

    def __getitem__(self, index: int) -> ndarray:
        return self.ratios[index]


_LAZY = {"parts11": Parts11, "box-crop": BoxCrop, "box-ratio": BoxRatio}
r"""The inputs computed from the files of a segment as frames are read."""


class Segments(Dataset):
    r"""The segments of a partition, with the contract of OpenGait's
    ``DataSet``. An input is a file of a segment (`e.g.`,
    ``1-silhouettes``), a file of a derived store (`e.g.`,
    ``heatmap/heatmap``), or one of ``_LAZY``. Files are memory-mapped, so
    that only the frames that are sampled are read."""

    def __init__(self, data_cfg: dict, training: bool):
        r"""
        :param dict data_cfg: ``data_cfg`` of the config: ``dataset_root``,
            ``derived_root``, ``dataset_partition`` and ``inputs``.
        :param bool training: Whether to read the training segments.
        """

        from json import loads
        from pathlib import Path

        from .partition import levels

        partition = loads(Path(data_cfg["dataset_partition"]).read_text())
        root = Path(data_cfg["dataset_root"])
        self.derived = Path(data_cfg["derived_root"])
        self.inputs = data_cfg["inputs"]

        self.seqs_info = [
            [*levels(seq), root.joinpath(*levels(seq))]
            for seq in partition["TRAIN_SEQS" if training else "TEST_SEQS"]
        ]
        self.label_list = [info[0] for info in self.seqs_info]
        self.types_list = [info[1] for info in self.seqs_info]
        self.views_list = [info[2] for info in self.seqs_info]
        self.label_set = sorted(set(self.label_list))
        self.indices_dict = {label: [] for label in self.label_set}
        for index, label in enumerate(self.label_list):
            self.indices_dict[label].append(index)

    def __len__(self) -> int:
        return len(self.seqs_info)

    def __read(self, folder: Path, name: str):
        r"""Returns an input of a segment.

        :param Path folder: The segment.
        :param str name: The input.
        """

        from numpy import load

        if name in _LAZY:
            return _LAZY[name](folder)

        if "/" in name:
            store, file = name.split("/")
            relative = folder.relative_to(folder.parents[2])
            return load(
                self.derived / store / relative / f"{file}.npy",
                mmap_mode="r",
                allow_pickle=False,
            )

        return load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)

    def __getitem__(self, index: int) -> tuple[list, list]:
        r"""Returns the inputs of a segment and its subject, type, segment
        and directory.

        :raises ValueError: Raises an error if the inputs differ in length.
        """

        info = self.seqs_info[index]
        data = [self.__read(info[-1], name) for name in self.inputs]

        if len({len(d) for d in data}) != 1:
            raise ValueError(
                f"The inputs {self.inputs} of {info[-1]} differ in length: "
                f"{[len(d) for d in data]}."
            )

        return data, info
