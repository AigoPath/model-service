"""The value types this repo knows: the scan, their formats and the media-type lookup."""

from __future__ import annotations

import pytest

from components.value_types import (
    VALUE_TYPES,
    ValueTypeError,
    get,
    of_media_type,
)


NAMES = [
    "embedding",
    "image",
    "regions",
    "scores",
    "slide",
    "table",
    "value",
]


def test_every_type_is_found_by_the_scan_under_its_modules_name() -> None:
    assert sorted(VALUE_TYPES) == NAMES
    assert all(get(name).name == name for name in NAMES)


def test_an_unknown_name_is_refused_with_the_known_ones() -> None:
    with pytest.raises(ValueTypeError, match=r"no value type 'nothing'.*embedding"):
        get("nothing")


def test_the_types_with_a_file_format() -> None:
    linked = {t.name: t.format.name for t in VALUE_TYPES.values() if t.format}

    assert linked == {
        "regions": "regions",
        "scores": "score_grid",
        "table": "embedding_table",
        "value": "value",
    }
    assert {n for n, t in VALUE_TYPES.items() if t.writer is not None} == {
        "scores",
        "table",
        "value",
    }


def test_a_stored_media_type_names_its_value_type() -> None:
    assert of_media_type("application/vnd.rationai.value+json;version=1") is get(
        "value"
    )
    assert of_media_type("application/vnd.rationai.score-grid+npz; version=1") is get(
        "scores"
    )
    assert of_media_type("application/vnd.rationai.score-grid+npz; version=2") is None
    assert of_media_type("image/tiff") is None
