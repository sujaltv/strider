#!/usr/bin/env python3

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def models(configs: Path) -> dict[str, dict]:
    r"""Returns the models that ``strider train`` trains, one per file
    ``configs/MODEL.yaml``. Per model:

    - ``store``: the derived store that ``--prepare`` writes, if any;
    - ``notes``: how training departs from the base configs, if it does;
    - ``stages``: what is trained, in order. A stage has ``base`` (the
      OpenGait config that it was made from, relative to OpenGait's
      ``configs``) and ``config`` (the complete OpenGait config, with the
      inputs in ``data_cfg.inputs``), and optionally ``name`` (the
      subdirectory of the stage, for all but the last), ``weights``
      (``model_cfg`` keys and their pretrained files) and ``restore`` (a
      pretrained file, or the names of earlier stages to start from).

    The paths, the number of classes, the loader workers and the
    checkpoints are filled in at run time
    (:py:func:`strider.train.config.resolve`).

    :param Path configs: Directory of the model configs.

    :returns dict[str, dict]: The models, by name.

    :raises FileNotFoundError: Raises an error if ``configs`` holds no
        model.
    """

    from yaml import safe_load

    found = {
        file.stem: safe_load(file.read_text())
        for file in sorted(configs.glob("*.yaml"))
    }
    if not found:
        raise FileNotFoundError(f"{configs} holds no model configs.")

    return found


def model(name: str, configs: Path) -> dict:
    r"""Returns a model of :py:func:`models`.

    :param str name: The model (`e.g.`, ``biggait``).
    :param Path configs: Directory of the model configs.

    :returns dict: The model.

    :raises ValueError: Raises an error if ``configs`` has no such model.
    """

    known = models(configs)
    if name not in known:
        raise ValueError(
            f"{configs} has no model {name!r}; the models are "
            f"{', '.join(known)}."
        )

    return known[name]


def describe(configs: Path) -> str:
    r"""Returns a table of the models: inputs, derived store, pretrained
    weights and iterations.

    :param Path configs: Directory of the model configs.

    :returns str: The table, one model per line.
    """

    lines = []

    for name, spec in models(configs).items():
        stages = spec["stages"]
        cfgs = [stage["config"] for stage in stages]
        inputs = sorted({i for c in cfgs for i in c["data_cfg"]["inputs"]})
        weights = []
        for stage in stages:
            weights += stage.get("weights", {}).values()
            # a list names earlier stages, not files
            if isinstance(stage.get("restore"), str):
                weights.append(stage["restore"])

        iterations = [c["trainer_cfg"]["total_iter"] for c in cfgs]

        lines.append(
            f"\r • {name}: {', '.join(inputs)}; "
            f"store {spec.get('store', 'none')}; "
            f"weights {', '.join(weights) or 'none'}; "
            f"{' + '.join(f'{i:,}' for i in iterations)} iterations"
        )

    return "\n".join(lines)
