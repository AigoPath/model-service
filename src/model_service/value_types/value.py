"""`value`: one scalar, a bool, a number or a string."""

from __future__ import annotations

import numpy as np

from model_service.value_types.declaration import ValueType
from model_service.value_types.raw import JsonEncoding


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


VALUE_TYPE = ValueType(
    name="value",
    description="One scalar: a bool, a number or a string.",
    check=check,
    format="value",
    raw_encoding=JsonEncoding(),
)
