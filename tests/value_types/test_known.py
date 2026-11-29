"""The value types this repo knows: the scan and their links to formats."""

from __future__ import annotations

import pytest

from model_service.formats.known import FORMATS
from model_service.value_types import VALUE_TYPES, ValueTypeError, get, scan


NAMES = [
    "embedding",
    "image",
    "scores",
    "slide",
    "table",
    "value",
]


def test_every_initial_type_is_found_by_the_scan() -> None:
    assert sorted(VALUE_TYPES) == NAMES
    assert all(get(name).name == name for name in NAMES)


def test_two_modules_declaring_one_name_fail_the_scan() -> None:
    with pytest.raises(ValueTypeError, match=r"'twin'.*first.*second"):
        scan("tests.support.broken_value_types.duplicate")


def test_an_unknown_name_is_refused_with_the_known_ones() -> None:
    with pytest.raises(ValueTypeError, match=r"no value type 'nothing'.*embedding"):
        get("nothing")


def test_a_types_file_format_is_one_this_repo_writes() -> None:
    linked = {t.name: t.format for t in VALUE_TYPES.values() if t.format}

    assert linked == {
        "scores": "score_grid",
        "table": "embedding_table",
        "value": "value",
    }
    assert set(linked.values()) <= set(FORMATS)


def test_the_types_with_a_file_format_can_write_it() -> None:
    assert {n for n, t in VALUE_TYPES.items() if t.writer is not None} == {
        n for n, t in VALUE_TYPES.items() if t.format is not None
    }
