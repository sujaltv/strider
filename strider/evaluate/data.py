#!/usr/bin/env python3

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, final

if TYPE_CHECKING:
    from pathlib import Path

    from pandas import DataFrame, Series

    from strider.stats import Data


def __benchmark() -> dict[str, dict]:
    r"""Returns the models, families, protocols and datasets of
    ``static/benchmark.yaml``."""

    from pathlib import Path

    from yaml import safe_load

    file = Path(__file__).resolve().parent.parent / "static/benchmark.yaml"

    return safe_load(file.read_text(encoding="utf-8"))


__BENCHMARK = __benchmark()

MODELS = {
    model: (found["name"], found["family"])
    for model, found in __BENCHMARK["models"].items()
}
r"""The name and the family of the inputs of every model (a file
``configs/MODEL.yaml``), in the order of the paper."""

FAMILIES = {
    family: ((found["bar"]["face"], found["bar"]["hatch"]), found["marker"])
    for family, found in __BENCHMARK["families"].items()
}
r"""The fill (face colour and hatch) of a bar and the marker of every
family, in the order of the keys."""

SUBTITLES = {
    family: found["subtitle"]
    for family, found in __BENCHMARK["families"].items()
}
r"""The family of a model as it is written under its name."""

PROTOCOLS = {
    protocol: (found["name"], found["test"], found["brief"])
    for protocol, found in __BENCHMARK["protocols"].items()
}
r"""The short name of every protocol, and what it tests, at length and in
brief."""

DATASETS = {
    dataset: (found["name"], found["marker"])
    for dataset, found in __BENCHMARK["datasets"].items()
}
r"""The name and the marker of every dataset of the published results."""


@final
@dataclass
class Benchmark:
    r"""Everything that the plots of the results read: the results of the
    models on the protocols, the published results, and the hours of the
    probe of every protocol. Each source is read once, and only when a plot
    asks for it.

    :raises FileNotFoundError: Raises an error if ``results`` is missing.
    """

    results: Path
    r"""The results of every model (``results.csv`` of the root of the
    models)."""

    dataset: Path
    r"""Root of the flat structure or of the shards."""

    output: Path
    r"""Where the table of the video headers (``stats.csv``) is kept."""

    annotations: str | None = None
    r"""Version of the annotations; the latest if ``None``. Default:
    ``None``."""

    refresh: bool = False
    r"""Whether to read the video headers again rather than reuse
    ``stats.csv``. Default: ``False``."""

    def __post_init__(self):
        if not self.results.is_file():
            raise FileNotFoundError(
                f"{self.results} is missing; strider evaluate writes it."
            )

    @cached_property
    def table(self) -> DataFrame:
        r"""The results, indexed by ``model`` and ``protocol``: ``rank1``,
        ``rank5`` and ``mAP``, in percent."""

        from pandas import read_csv

        return read_csv(self.results).set_index(["model", "protocol"])

    @cached_property
    def data(self) -> Data:
        r"""The dataset, as the plots of the statistics read it."""

        from strider.stats import Data

        return Data(self.dataset, self.output, self.annotations, self.refresh)

    @property
    def protocols(self) -> list[str]:
        r"""The protocols of the results, in the order of
        :py:data:`PROTOCOLS`."""

        found = set(self.table.index.get_level_values("protocol"))

        return [p for p in PROTOCOLS if p in found]

    @cached_property
    def hours(self) -> Series:
        r"""The tracklet hours of the probe of every protocol."""

        from pandas import Series

        return Series(
            {
                p: self.data.hours.reindex(self.data.protocols[p]["probe"])
                .fillna(0)
                .sum()
                for p in self.protocols
            }
        )

    @cached_property
    def published(self) -> dict[str, dict[str, float]]:
        r"""The published rank-1 of every model on every dataset that
        reports one (``static/published.json``), in percent."""

        from json import loads
        from pathlib import Path

        file = Path(__file__).resolve().parent.parent / "static/published.json"

        return {
            model: {
                name: found["rank1"]
                for name, found in datasets.items()
                if found.get("rank1") is not None
            }
            for model, datasets in loads(file.read_text())["methods"].items()
        }

    def get(self, model: str, protocol: str, metric: str) -> float | None:
        r"""Returns a result of a model on a protocol, or ``None`` if there
        is none.

        :param str model: The model (`e.g.`, ``biggait``).
        :param str protocol: The protocol (`e.g.`, ``protocol_1_1``).
        :param str metric: ``rank1``, ``rank5`` or ``mAP``.

        :returns float | None: The result, in percent.
        """

        if (model, protocol) not in self.table.index:
            return None

        return float(self.table.loc[(model, protocol), metric])

    def best(self, protocol: str) -> dict[str, tuple[str, float]]:
        r"""Returns the best model of every family on a protocol, by
        rank-1, in the order of :py:data:`FAMILIES`.

        :param str protocol: The protocol.

        :returns dict[str, tuple[str, float]]: The model and its rank-1, by
            family; a family without results is left out.
        """

        found = {}

        for model, (_, family) in MODELS.items():
            rank1 = self.get(model, protocol, "rank1")
            if rank1 is not None and rank1 > found.get(family, ("", -1))[1]:
                found[family] = (model, rank1)

        return {f: found[f] for f in FAMILIES if f in found}
