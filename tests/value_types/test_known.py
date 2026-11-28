"""The value types this repo knows: the scan, their links to formats and their data checks."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import box

from model_service.formats.known import FORMATS
from model_service.formats.region_values import RegionValue
from model_service.formats.regions import Region
from model_service.value_types import VALUE_TYPES, ValueTypeError, get, scan


NAMES = [
    "embedding",
    "image",
    "region_values",
    "regions",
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
        "regions": "regions",
        "region_values": "region_values",
        "value": "value",
    }
    assert set(linked.values()) <= set(FORMATS)


def test_scores_carry_a_scored_mask_and_embeddings_their_model() -> None:
    assert get("scores").fields == ("scored", "cell_size", "level_mpp")
    assert get("embedding").fields == ("model_id", "summary_names")
    assert get("image").fields == ("level_mpp",)
    assert get("table").fields == ("model_id", "summary_names", "coordinates", "grid")


def test_the_types_with_a_file_format_can_write_it() -> None:
    assert {n for n, t in VALUE_TYPES.items() if t.writer is not None} == {
        n for n, t in VALUE_TYPES.items() if t.format is not None
    }


def u8(*shape: int) -> np.ndarray:
    return np.zeros(shape, dtype=np.uint8)


def f32(*shape: int) -> np.ndarray:
    return np.zeros(shape, dtype=np.float32)


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("image", u8(3, 4, 5)),
        ("scores", f32(1, 4, 4)),
        ("scores", np.zeros((1, 1, 1), dtype=np.float16)),
        ("embedding", f32(8)),
        ("embedding", f32(2, 8)),
        ("table", f32(5, 8)),
        ("table", f32(5, 2, 8)),
        ("regions", (Region("a", box(0, 0, 1, 1)),)),
        ("regions", ()),
        ("region_values", (RegionValue("a", 0.5), RegionValue("b", None))),
        ("value", 0.5),
        ("value", "tumour"),
        ("value", np.float32(0.5)),
        ("slide", object()),
    ],
)
def test_data_of_the_type_passes_its_check(name: str, data: object) -> None:
    assert get(name).check(data) is None


@pytest.mark.parametrize(
    ("name", "data", "problem"),
    [
        ("image", f32(3, 4, 5), "uint8"),
        ("image", u8(1, 4, 5), "3 channels"),
        ("image", u8(3, 4), "3 dimensions"),
        ("image", [[1]], "an array"),
        ("scores", u8(1, 4, 4), "floating"),
        ("scores", f32(4, 4), "3 dimensions"),
        ("embedding", f32(2, 3, 4), "1 or 2 dimensions"),
        ("embedding", u8(8), "floating"),
        ("table", f32(5), "2 or 3 dimensions"),
        ("regions", (RegionValue("a", 1.0),), "Region"),
        ("regions", [Region("a", box(0, 0, 1, 1))], "tuple"),
        ("region_values", (Region("a", box(0, 0, 1, 1)),), "RegionValue"),
        ("value", [1], "scalar"),
        ("value", None, "scalar"),
        ("slide", f32(3, 4, 4), "lazy"),
    ],
)
def test_data_of_another_shape_fails_its_check_saying_why(
    name: str, data: object, problem: str
) -> None:
    found = get(name).check(data)

    assert found is not None
    assert problem in found
