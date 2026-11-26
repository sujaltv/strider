<p align="center">
    <img src="./docs/logo.png" height="65" alt="STRIDER" />

![](./docs/teaser.gif)
</p>

**Spatial Target Recognition and Identification at Extended Range (STRIDER)** is
a large-scale gait-recognition dataset of diverse videos of over 450 subjects,
recorded indoors and outdoors, at various distances of up to 1 kilometre, and at
elevated elevated angles of up to 43 degrees.

## Source

This repository contains useful scripts for restructuring the dataset, for
visualising annotations, and provides useful dataloaders. Collection details,
statistical and analytical studies, and relevant training and evaluation results
are discussed in the accompanying white paper.

The source is written in Python 3.15. Dependencies and environments are managed
with [`uv`](https://docs.astral.sh/uv/). If installed as a Python package in the
path, the command `strider` will be available in the CLI (which is `main.py`),
and `strider` is available as Python API (`from strider import ...`).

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

If working off of a cloned copy, instal the dependencies with `uv` in a virtual environment:

```sh
uv sync [--active] [--all-groups] [--all-extras]
```

### Usage

```sh
# if installed as a python package within the environment
strider --help

# executing from the source without installing
python main.py --help
```

## Licensing

The source code in this code base is released under the MIT
[Licence](./LICENCE), while the dataset is released under the [CC BY
4.0](https://creativecommons.org/licenses/by/4.0/).
