"""`region_values`: one number per region."""

from __future__ import annotations

from typing import TYPE_CHECKING

from model_service.formats import region_values as region_values_format
from model_service.formats.region_values import RegionValue
from model_service.value_types.declaration import ValueType


if TYPE_CHECKING:
    from pathlib import Path

    from components import Items


def check(data: object) -> str | None:
    """Check the data is a tuple of `RegionValue`.

    Args:
        data: The values.

    Returns:
        A sentence, or None.
    """
    if not isinstance(data, tuple):
        return (
            f"region_values data is a tuple of RegionValue, got {type(data).__name__}"
        )
    if not all(isinstance(item, RegionValue) for item in data):
        return "region_values data is a tuple of RegionValue"
    return None


def write(path: Path, item: Items) -> None:
    """Write the values as a `region_values` file.

    Args:
        path: The file to write.
        item: One item whose data is a tuple of `RegionValue`.
    """
    region_values_format.write(path, item.values[0])


VALUE_TYPE = ValueType(
    name="region_values",
    description="One number, or none, per region.",
    check=check,
    format="region_values",
    writer=write,
)
