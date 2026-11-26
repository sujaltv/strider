#!/usr/bin/env python3


def __get_pkg_version() -> str:
    r"""Returns the package version as a string."""

    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(__name__)
    except PackageNotFoundError:
        from pathlib import Path
        from tomllib import load

        pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
        if pyproject.is_file():
            with pyproject.open("rb") as fh:
                return load(fh)["project"]["version"] + "-dev"
        return "unknown"


def __get_pkg_licence() -> str:
    r"""Returns contents of the package licence."""

    from importlib.resources import files

    try:
        return (files(__name__) / "LICENCE").read_text(encoding="utf-8")
    except FileNotFoundError, ModuleNotFoundError:
        pass

    from pathlib import Path

    candidate = Path(__file__).resolve().parent.parent / "LICENCE"
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8")
    return ""


version = __get_pkg_version()
licence = __get_pkg_licence()
