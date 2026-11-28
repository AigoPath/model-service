"""How each value type reads and writes the raw route's bodies."""

from __future__ import annotations

import lz4.frame
import numpy as np
import pytest

from model_service.value_types import VALUE_TYPES, RawEncoding, get


def encoding(name: str) -> RawEncoding:
    found = get(name).raw_encoding
    assert found is not None
    return found


def test_only_the_types_that_cross_the_raw_route_have_an_encoding() -> None:
    assert {n for n, t in VALUE_TYPES.items() if t.raw_encoding} == {
        "embedding",
        "image",
        "scores",
        "table",
        "value",
    }


def test_an_image_body_is_channels_last_and_reads_channels_first() -> None:
    pixels = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)

    tile = encoding("image").decode(pixels.tobytes(), "uint8", (3, 4, 6))

    assert tile.shape == (3, 4, 6)
    np.testing.assert_array_equal(tile, pixels.transpose(2, 0, 1))


def test_another_body_is_the_arrays_bytes_in_its_dtype_with_one_size_inferred() -> None:
    values = np.arange(12, dtype=np.float32).reshape(4, 3)

    read = encoding("embedding").decode(values.tobytes(), "float32", (-1, 3))

    np.testing.assert_array_equal(read, values)


def test_a_single_score_replies_as_json_and_a_map_as_lz4_bytes() -> None:
    single = encoding("scores").reply(np.array([[[0.25]]], np.float32), {})
    scores = np.linspace(0, 1, 8, dtype=np.float32).reshape(2, 2, 2)
    mapped = encoding("scores").reply(scores, {})

    assert (single.content, single.media_type, single.headers) == (
        b"0.25",
        "application/json",
        {},
    )
    assert mapped.media_type == "application/octet-stream"
    assert mapped.headers == {}
    assert lz4.frame.decompress(mapped.content) == scores.tobytes()


def test_an_embedding_replies_with_its_shape_cast_to_the_asked_dtype() -> None:
    features = np.arange(6, dtype=np.float32).reshape(2, 3)

    default = encoding("embedding").reply(features, {})
    half = encoding("embedding").reply(features, {"x-output-dtype": "Float16"})

    assert default.headers == half.headers == {"x-output-shape": "(2, 3)"}
    assert lz4.frame.decompress(default.content) == features.tobytes()
    assert lz4.frame.decompress(half.content) == features.astype(np.float16).tobytes()


@pytest.mark.parametrize(
    ("headers", "runs"),
    [
        ({}, True),
        ({"x-pool-tokens": "true"}, True),
        ({"x-pool-tokens": "False"}, False),
    ],
)
def test_only_an_embedding_can_ask_to_skip_the_post_steps(
    headers: dict[str, str], runs: bool
) -> None:
    assert encoding("embedding").runs_post(headers) is runs
    assert encoding("scores").runs_post(headers) is True


def test_a_value_replies_as_json() -> None:
    assert encoding("value").reply(np.float32(0.5), {}).content == b"0.5"
    assert encoding("value").reply(np.array([True]), {}).content == b"true"
