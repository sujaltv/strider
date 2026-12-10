#!/bin/sh

# Fetches OpenGait at the pinned commit, applies STRIDER's patch, and
# installs it into the working environment

set -eu

OPENGAIT_REPO=https://github.com/ShiqiYu/OpenGait
OPENGAIT_COMMIT=0efafd4779f127fbce34f22aff301bd82e923da5

# run from the project root; absolute, as git -C reads it from the clone
PATCH="$PWD/scripts/OpenGait.diff"

# uv sync --active would otherwise create a new .venv
if [ -z "${VIRTUAL_ENV:-}" ]; then
    echo "No venv is active; activate the shared one (.envrc)." >&2
    exit 1
fi

# where pyproject.toml (and so uv) expects OpenGait
OPENGAIT_DST_DIR=$("$VIRTUAL_ENV/bin/python" -c '
from pathlib import Path
from tomllib import loads

path = loads(Path("pyproject.toml").read_text())["tool"]["uv"]["sources"][
    "opengait"
]["path"]
print(path)
')

# 1. fetch upstream at the pinned commit
if [ ! -d "$OPENGAIT_DST_DIR/.git" ]; then
    git clone "$OPENGAIT_REPO" "$OPENGAIT_DST_DIR"
    git -C "$OPENGAIT_DST_DIR" checkout --quiet "$OPENGAIT_COMMIT"
fi

# 2. apply the patch, unless it is applied already
if git -C "$OPENGAIT_DST_DIR" apply --reverse --check "$PATCH" 2>/dev/null; then
    echo "The patch is applied already."
else
    git -C "$OPENGAIT_DST_DIR" apply "$PATCH"
fi

# 3. install it into the shared venv
uv sync --active --frozen --all-groups --reinstall-package opengait
