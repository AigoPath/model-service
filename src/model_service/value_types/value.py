"""`value`: one scalar, a bool, a number or a string."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from model_service.formats import value as value_format
from model_service.value_types.declaration import ValueType
from model_service.value_types.raw import JsonEncoding


if TYPE_CHECKING:
    from pathlib import Path

    from components import Items


def check(data: object) -> str | None:
    """Check the data is a scalar.

    Args:
        data: The scalar.

    Returns:
        A sentence, or None.
    """
    if isinstance(data, bool | int | float | str | np.generic):
        return None
    return f"value data is a scalar (bool, number or string), got {type(data).__name__}"


def write(path: Path, item: Items) -> None:
    """Write the scalar as a `value` file.

    Args:
        path: The file to write.
        item: One item whose data is a scalar.
    """
    scalar = item.values[0]
    value_format.write(
        path, scalar.item() if isinstance(scalar, np.generic) else scalar
    )


VALUE_TYPE = ValueType(
    name="value",
    description="One scalar: a bool, a number or a string.",
    check=check,
    format="value",
    raw_encoding=JsonEncoding(),
    writer=write,
)
