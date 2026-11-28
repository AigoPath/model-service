"""What a value type declares, and the checks its modules share."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from components import Items
    from model_service.formats.media_type import Format
    from model_service.value_types.raw import RawEncoding


class ValueTypeError(ValueError):
    """A value type that is unknown, or declared twice."""


def accept_anything(data: object) -> str | None:
    """The check of a type whose data has no rule beyond its container.

    Args:
        data: One item's data.

    Returns:
        None.
    """
    return None


@dataclass(frozen=True)
class ValueType:
    """A value type's declaration.

    Attributes:
        name: The name `Value.type` carries, e.g. `scores`.
        description: One sentence on what the data is.
        check: Takes one item's data and returns what is wrong with it, or
            None if it is of this type.
        fields: The metadata an item or a value of this type may carry beside
            its data, e.g. `model_id` on an embedding.
        format: The name of the data format a value of this type is written
            in (`formats/`), or None if it has no file form.
        raw_encoding: How the raw inference route reads and writes it, or
            None if it never goes over that route.
        writer: Writes one item of this type in its `format`, or None if the
            type has no file form.
        module: The module that declares it, filled in by the scan.
    """

    name: str
    description: str
    check: Callable[[object], str | None] = accept_anything
    fields: tuple[str, ...] = ()
    format: str | None = None
    raw_encoding: RawEncoding | None = None
    writer: Callable[[Path, Items], None] | None = None
    module: str = field(default="", compare=False)

    def file_format(self) -> Format:
        """The data format a value of this type is written in.

        Returns:
            The format: its extension and media type say what the file is.

        Raises:
            ValueTypeError: If the type has no file format.
        """
        if self.format is None:
            raise ValueTypeError(f"the value type `{self.name}` has no file format")
        from model_service.formats.known import get_format

        return get_format(self.format)

    def write(self, path: Path, item: Items) -> None:
        """Write one item in this type's data format.

        This is where a final value becomes a file: a gather or the `write`
        output hands over the item, and the type knows its format's layout.

        Args:
            path: The file to write.
            item: One item of this type, with the metadata its `fields` name.

        Raises:
            ValueTypeError: If the type has no file format.
            ValueError: If the item lacks metadata the format needs.
        """
        if self.writer is None:
            raise ValueTypeError(f"the value type `{self.name}` has no file format")
        self.writer(path, item)


def array_problem(
    data: object,
    what: str,
    dtype: str,
    ndims: tuple[int, ...],
    channels: int | None = None,
) -> str | None:
    """What is wrong with data that should be an array of one dtype family and rank.

    Args:
        data: One item's data.
        what: The type's name, for the message.
        dtype: A NumPy dtype name (`uint8`) or `floating` for any float.
        ndims: The ranks it may have.
        channels: The size of the first axis, if it must be one.

    Returns:
        A sentence, or None if the data is such an array.
    """
    if not isinstance(data, np.ndarray):
        return f"{what} data is an array, got {type(data).__name__}"
    if dtype == "floating":
        if not np.issubdtype(data.dtype, np.floating):
            return f"{what} data is floating point, got {data.dtype}"
    elif data.dtype != np.dtype(dtype):
        return f"{what} data is {dtype}, got {data.dtype}"
    if data.ndim not in ndims:
        wanted = " or ".join(map(str, ndims))
        return f"{what} data has {wanted} dimensions, got {data.ndim}"
    if channels is not None and data.shape[0] != channels:
        return f"{what} data has {channels} channels, got {data.shape[0]}"
    return None
