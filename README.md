<p align="center">
    <img src="./docs/logo.png" height="65" alt="STRIDER" />

![](./docs/teaser.gif)
</p>

**Spatial Target Recognition and Identification at Extended Range (STRIDER)** is
a large-scale gait-recognition dataset of diverse videos of over 450 subjects,
recorded indoors and outdoors, at various distances of up to 1 kilometre, and at
elevated angles of up to 43 degrees.

## Source

This repository contains useful scripts for restructuring the dataset, for
visualising annotations, and provides useful dataloaders. Collection details,
statistical and analytical studies, and relevant training and evaluation results
are discussed in the accompanying white paper.

The source is written in Python 3.15. Dependencies and environments are managed
with [`uv`](https://docs.astral.sh/uv/). If installed as a Python package in the
path, the command `strider` will be available in the CLI (which is
`./strider/cli.py`), and `strider` is available as Python API (`from strider
import ...`).

### Installation

The source can be directly installed from GitHub:

```sh
# with pip
pip install git+https://github.com/sujaltv/strider.git

# with uv, just installation
uv pip install git+https://github.com/sujaltv/strider.git

# with uv, to add as a dependency to the project managed by uv
uv add git+https://github.com/sujaltv/strider.git
```

If working off of a cloned copy, instal the dependencies with `uv` in a virtual
environment:

```sh
uv sync [--active] [--all-groups] [--all-extras]
```

> [!IMPORTANT]
> The above command will fail unless the patched version of OpenGait is
> locally available (see the Training section below).

### Usage

```sh
# if installed as a python package within the environment
strider --help

# executing from the source without installing
python -m strider.cli --help
```

## Dataset

The dataset is available as shards and can be restructured into the OpenGait
format. Further details are in [DATASET](./docs/DATASET.md).

## Training

The models with which the dataset is benchmarked come from their implementation
in OpenGait. OpenGait is patched into an installable package, with a hook to
read STRIDER and correct GPU placement under DDPW (which `strider train` uses
for multi-GPU and SLURM runs). The patch is `./scripts/OpenGait.diff`. Within
the project's environment, download, patch, and instal OpenGait with
`./scripts/patch_opengait.sh` from the project root:

```sh
sh ./scripts/patch_opengait.sh
```

Configurations with which the models were trained are in `./configs`. To start
training, run:

```sh
strider train \
    --model MODEL_NAME \
    --configs CONFIGS_DIR \
    --dataset OPEN_GAIT_DIR \
    --source SHARDS_DIR \
    --output DEST_DIR
    ... # GPU/SLURM configs
```

`MODEL_NAME` corresponds to the file name of the configuration YAML files in
`CONFIGS_DIR` (*e.g.*, `biggait`, `gaittr`, *etc*).

Note that the inputs to some models are not readily available in the sharded or
OpenGait-structure formats. These need to be computed before training, and the
flag `--prepare` accomplishes this:

```sh
strider train \
    --prepare \
    ...
```

The following models require `--prepare`: `gaitedge`, `skeletongait`,
`skeletongait++`, `multigait++`, and `denoisinggait`. The derived inputs are
saved at `--derived DERIVED_DIR`, once per model; pass the same `--derived
DERIVED_DIR` when training.

For more CLI API, run `strider train --help`.

## Evaluation

Trained models are evaluated on the eight protocols, with enrolment as the
gallery. To evaluate, run:

```sh
strider evaluate \
    --model MODEL_NAME [MODEL_NAME ...] \
    --models MODELS_DIR \
    --results RESULTS_DIR \
    --dataset OPEN_GAIT_DIR \
    --source SHARDS_DIR
    ... # GPU/SLURM configs
```

`MODELS_DIR` is the `--output DEST_DIR` of training; without `--model`, every
trained model in it is evaluated. Each model writes its embeddings and
`results.csv` (rank-1, rank-5 and mAP per protocol) to
`RESULTS_DIR/MODEL_NAME/`, and its results into its model card. The results
of all models are gathered in `RESULTS_DIR/results.csv`. A run that
stops resumes where it stopped; `strider evaluate --list` shows which models
are trained and evaluated.

The models that need `--prepare` for training need it for evaluation too, for
the clips of the protocols. Pass the same `--derived DERIVED_DIR` as in
training:

```sh
strider evaluate \
    --prepare \
    ...
```

Of these, only `denoisinggait` needs GPUs to prepare; prepare it on its own.

To plot and tabulate the results (`result-*.pdf` and `results.tex`), run:

```sh
strider evaluate plot \
    --results RESULTS_DIR/results.csv \
    --dataset SHARDS_DIR \
    --output PLOTS_DIR
```

For more CLI API, run `strider evaluate --help` and `strider evaluate plot
--help`.

Evaluation results are in [RESULTS](./docs/RESULTS.md).

## Licensing

This code base is made available under the MIT
[Licence](./LICENCE), while the dataset is released under the [CC BY
4\.0](https://creativecommons.org/licenses/by/4.0/).
