"""What a value type declares."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from components import Items
    from model_service.formats.media_type import Format
    from model_service.value_types.raw import RawEncoding


class ValueTypeError(ValueError):
    """A value type that is unknown, or declared twice."""


@dataclass(frozen=True)
class ValueType:
    """A value type's declaration.

    Attributes:
        name: The name `Value.type` carries, e.g. `scores`.
        description: One sentence on what the data is.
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

        This is where a final value becomes a file: the runner hands over
        the pipeline's last item, and the type knows its format's layout.

        Args:
            path: The file to write.
            item: One item of this type, with what its format needs beside
                the data, e.g. a table's `rows`.

        Raises:
            ValueTypeError: If the type has no file format.
            ValueError: If the item lacks metadata the format needs.
        """
        if self.writer is None:
            raise ValueTypeError(f"the value type `{self.name}` has no file format")
        self.writer(path, item)
