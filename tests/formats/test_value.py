"""The `value` data format: one JSON scalar per slide, for EMPAIA primitives."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from components.value_types import value
from components.value_types.declaration import UnsupportedFormat


if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("scalar", [True, 3, 0.25, "benign"])
def test_a_scalar_reads_back_as_written(tmp_path: Path, scalar: object) -> None:
    path = tmp_path / "score.json"

    value.write(path, scalar)  # type: ignore[arg-type]

    assert value.read(path) == scalar


def test_a_file_that_holds_no_scalar_is_refused(tmp_path: Path) -> None:
    listed = tmp_path / "listed.json"
    listed.write_text('{"value": [1, 2]}')

    with pytest.raises(ValueError, match="not a bool, number or string"):
        value.read(listed)


def test_an_unknown_version_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "score.json"
    value.write(path, 1)

    with pytest.raises(UnsupportedFormat):
        value.read(path, "application/vnd.rationai.value+json; version=2")
