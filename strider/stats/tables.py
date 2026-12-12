#!/usr/bin/env python3

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

_PLACEHOLDER = r"<<([^<>]+)>>"
r"""A value to fill in a template, `e.g.`, ``<<1.1:gallery:clips>>``."""


def short(protocol: str) -> str:
    r"""Returns the name of a protocol as the templates write it, `e.g.`,
    ``1.1`` for ``protocol_1_1``.

    :param str protocol: The protocol, as ``protocols.yaml`` names it.

    :returns str: The short name.
    """

    return protocol.removeprefix("protocol_").replace("_", ".")


def tabulate(name: str, values: dict[str, str], file: Path) -> None:
    r"""This function fills the ``tabular`` of ``static/NAME.tex`` with
    values and writes it atomically.

    :param str name: The template (`e.g.`, ``stats``).
    :param dict[str, str] values: The text of every placeholder, by its
        name between ``<<`` and ``>>``.
    :param Path file: The file to write.

    :raises ValueError: Raises an error if the template and the values do
        not name the same placeholders, so that no row is stale or left
        out.
    """

    from pathlib import Path
    from re import findall, sub

    from strider.fs.utils import atomic

    template = (
        Path(__file__).resolve().parent.parent / "static" / f"{name}.tex"
    ).read_text()
    found = set(findall(_PLACEHOLDER, template))

    if unknown := found - set(values):
        raise ValueError(
            f"static/{name}.tex names {len(unknown)} values that the data "
            f"lacks (e.g., {min(unknown)})."
        )
    if missing := set(values) - found:
        raise ValueError(
            f"static/{name}.tex lacks {len(missing)} values of the data "
            f"(e.g., {min(missing)})."
        )

    with atomic(file) as tmp:
        tmp.write_text(sub(_PLACEHOLDER, lambda m: values[m[1]], template))
