"""What a value type declares, and the versioned vendor media type of its file format.

A format's media type is `application/vnd.rationai.<type name>+<container>;
version=N`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from components._kinds.items import Items
    from components.value_types.raw import RawEncoding


class ValueTypeError(ValueError):
    """A value type that is unknown."""


class UnsupportedFormat(ValueError):
    """A stored output whose media type or version this reader does not know."""


def normalised(value: str) -> str:
    """A media type with the whitespace around its parameters removed.

    Args:
        value: E.g. `application/x; version=1`.

    Returns:
        E.g. `application/x;version=1`.
    """
    return ";".join(part.strip() for part in value.split(";"))


def require(given: str, known: tuple[str, ...]) -> None:
    """Refuse a media type that is none of the versions a reader knows.

    Args:
        given: The stored output's media type.
        known: The media types the reader can read.

    Raises:
        UnsupportedFormat: If `given` is not one of `known`.
    """
    if normalised(given) not in {normalised(k) for k in known}:
        raise UnsupportedFormat(
            f"cannot read `{given}`; this reader knows {', '.join(known)}"
        )


@dataclass(frozen=True)
class Format:
    """A data format's declaration: what callers learn without opening its module.

    Attributes:
        name: The format's name, e.g. `score_grid`.
        version: The layout version; a layout change bumps it.
        extension: The file name suffix, without the dot.
        type_name: Its name in the media type, e.g. `score-grid`.
        container: The media type's suffix, e.g. `npz` or `hdf5`.
    """

    name: str
    version: int
    extension: str
    type_name: str
    container: str

    @property
    def media_type(self) -> str:
        """The versioned vendor media type outputs of this format are stored with."""
        return (
            f"application/vnd.rationai.{self.type_name}+{self.container}; "
            f"version={self.version}"
        )

    @property
    def known(self) -> tuple[str, ...]:
        """Every media type the format's reader takes: its own version."""
        return (self.media_type,)


@dataclass(frozen=True)
class ValueType:
    """A value type's declaration.

    Attributes:
        description: One sentence on what the data is.
        format: The data format a value of this type is stored in, or None
            if it has no file form.
        raw_encoding: How the raw inference route reads and writes it, or
            None if it never goes over that route.
        writer: Writes one item of this type in its `format`, or None if a
            pipeline never ends in it.
        name: The name `Value.type` carries, e.g. `scores`: the name of the
            declaring module, filled in by the scan, so no two types share one.
        module: The module that declares it, filled in by the scan; its
            docstring is the format's reference page.
    """

    description: str
    format: Format | None = None
    raw_encoding: RawEncoding | None = None
    writer: Callable[[Path, Items], None] | None = None
    name: str = field(default="", compare=False)
    module: str = field(default="", compare=False)
