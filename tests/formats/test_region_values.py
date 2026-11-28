"""`region_values` v1: what the reader takes and refuses."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from model_service.formats import region_values
from model_service.formats.region_values import RegionValue


if TYPE_CHECKING:
    from pathlib import Path


def test_written_values_read_back(tmp_path: Path) -> None:
    path = tmp_path / "values.json"
    values = (RegionValue("a", 0.25), RegionValue("glass", None))
    region_values.write(path, values)

    assert region_values.read(path) == values


@pytest.mark.parametrize(
    "text",
    [
        '{"regions": [{"id": "a", "value": true}]}',
        '{"regions": [{"id": "a", "value": NaN}]}',
        '{"regions": [{"id": 1, "value": 0.5}]}',
        '{"regions": {}}',
    ],
    ids=["bool", "nan", "number id", "not a list"],
)
def test_a_malformed_file_is_refused(tmp_path: Path, text: str) -> None:
    path = tmp_path / "values.json"
    path.write_text(text)

    with pytest.raises(ValueError):
        region_values.read(path)
