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

The dataset can be structured in three ways, for three different purposes:

1. **[WebDataset](https://github.com/webdataset/webdataset)** makes it
   easy to distribute the datasets as "shards", which allows downloading the complete
   dataset or only parts of the dataset which are of interest, such as the
   recordings alone, one version of the annotations, or one kind of annotation.
   This is the structure in which STRIDER is made available, and the following
   illustrates the layout:

   ```txt
   ROOT/
    ├─ manifest.csv
    ├─ protocols.yaml
    ├─ data/                            # rgb recordings
    │   ├─ index.csv                    # key, shard number, T
    │   ├─ rgb-000000.tar
    │   │   ├─ S001/00204.mp4
    │   │   ├─ S001/00205.mp4
    │   │   ╰─ ...
    │   ├─ rgb-000001.tar
    │   ╰─ ...
    ╰─ annotations/
        ╰─ v0/                          # annotations by version
            ├─ bbox/
            │   ├─ meta.json
            │   ├─ index.csv            # key, shard number, T
            │   ├─ bbox-000000.tar
            │   │   ├─ S001/00204.bbox.npy
            │   │   ├─ S001/00205.bbox.npy
            │   │   ╰─ ...
            │   ├─ bbox-000001.tar
            │   ╰─ ...
            ├─ silhouettes/
            │   ├─ meta.json
            │   ├─ index.csv
            │   ├─ silhouettes-000000.tar
            │   │   ├─ S001/00204.silhouettes.npz
            │   │   ╰─ ...
            │   ╰─ ...
            ├─ parts/
            │   ├─ meta.json
            │   ├─ index.csv
            │   ├─ parts-000000.tar
            │   │   ├─ S001/00204.parts.npz
            │   │   ╰─ ...
            │   ╰─ ...
            ├─ 2d-pose/
            │   ├─ meta.json
            │   ├─ index.csv
            │   ├─ 2d-pose-000000.tar
            │   │   ├─ S001/00204.2d-pose.npz
            │   │   ╰─ ...
            │   ╰─ ...
            ├─ 3d/
            │   ├─ meta.json
            │   ├─ index.csv
            │   ├─ 3d-000000.tar
            │   │   ├─ S001/00204.3d.npz
            │   │   ╰─ ...
            │   ╰─ ...
            ╰─ optical-flow/
                ├─ meta.json
                ├─ index.csv
                ├─ optical-flow-000000.tar
                │   ├─ S001/00204.optical-flow.npz
                │   ╰─ ...
                ╰─ ...
   ```

   The files of a clip carry the same key (*e.g.*, `S001/00204`) in every
   shard, whether of recordings or of any kind of annotation. Annotations are
   versioned: `v0` is the current version.

2. The dataset can be organised into the **[OpenGait
   format](https://github.com/ShiqiYu/OpenGait/tree/master/datasets)**; this
   format is useful for training and evaluating gait recognition models with the OpenGait implementation of models. The following is the resulting structure (with any specific version of annotations):

   ```txt
   ROOT/
    ├─ meta.json                        # annotation version, among others
    ├─ S001/                            # subject
    │   ├─ phase1-clothing1/            # phase-clothing
    │   │   ├─ 00204-000/               # clip-segment
    │   │   │   ├─ 0-bbox.npy           # float32 (T, 9)
    │   │   │   ├─ 1-silhouettes.npy    # uint8 (T, 64, 44)
    │   │   │   ├─ 2-parts.npy          # uint8 (T, 64, 44)
    │   │   │   ├─ 3-pose2d.npy         # float32 (T, 17, 3)
    │   │   │   ├─ 4-smpl.npy           # float32 (T, 85)
    │   │   │   ├─ 5-oflow.npy          # float16 (T, 2, 128, 96)
    │   │   │   ├─ 6-frames.npy         # int64 (T, 2)
    │   │   │   ╰─ 7-rgb.npy            # uint8 (T, 3, 256, 192)
    │   │   ├─ 00204-001/
    │   │   ...
    │   ├─ phase2-clothing1/
    │   ...
    ╰─ ...
   ```

   A segment is an unbroken run of frames of the subject within a clip, as
   given by the boxes of the chosen version. This structuring can be created
   from the distributed shards:

   ```sh
   strider fs shards2opengait \
     --src SHARDS_DIR \
     --dst OPEN_GAIT_DIR \
     --annotations v0
   ```

3. A **flat structure**, followed during the curation and annotation of the
   dataset and from which shards are created:

   ```txt
   ROOT/
    ├─ manifest.csv
    ├─ protocols.yaml
    ├─ data/                            # rgb recordings
    │   ├─ S001/                        # subject
    │   │   ├─ 00204.mp4                # clip
    │   │   ╰─ ...
    │   ├─ S002/                        # subject
    │   ╰─ ...
    ╰─ annotations/
        ╰─ v0/                          # annotations by version
            ├─ bbox/
            │   ├─ meta.json
            │   ├─ S001/
            │   │   ├─ 00204.npy
            │   │   ╰─ ...
            │   ...
            ├─ silhouettes/
            │   ├─ meta.json
            │   ├─ S001/
            │   │   ├─ 00204.npz
            │   │   ╰─ ...
            │   ...
            ├─ parts/
            │   ├─ meta.json
            │   ├─ S001/
            │   │   ├─ 00204.npz
            │   │   ╰─ ...
            │   ...
            ├─ 2d-pose/
            │   ├─ meta.json
            │   ├─ S001/
            │   │   ├─ 00204.npz
            │   │   ╰─ ...
            │   ...
            ├─ 3d/
            │   ├─ meta.json
            │   ├─ S001/
            │   │   ├─ 00204.npz
            │   │   ╰─ ...
            │   ...
            ╰─ optical-flow/
                ├─ meta.json
                ├─ S001/
                │   ├─ 00204.npz
                │   ╰─ ...
                ...
   ```

   Publicly distributed shards are created from this structure; every
   version of the annotations is sharded separately:

   ```sh
   strider fs flat2shards \
     --src FLAT_DIR \
     --dst SHARDS_DIR
   ```

   It is also possible to restructure the flat structure into the OpenGait format directly:

   ```sh
   strider fs flat2opengait \
     --src FLAT_DIR \
     --dst OPEN_GAIT_DIR \
     --annotations v0
   ```

To obtain the various statistics of the dataset reported, run `strider stats
--dataset FLAT_DIR`.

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
    --source FLAT_DIR \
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
    --source FLAT_DIR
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
    --dataset FLAT_DIR \
    --output PLOTS_DIR
```

For more CLI API, run `strider evaluate --help` and `strider evaluate plot
--help`.

## Licensing

This code base is made available under the MIT
[Licence](./LICENCE), while the dataset is released under the [CC BY
4\.0](https://creativecommons.org/licenses/by/4.0/).
