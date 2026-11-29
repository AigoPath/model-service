"""Raw route encodings: when post steps run, and how a value replies.

Bodies and replies of images, scores and embeddings are pinned end to end by
`tests/model_host/test_raw_replies.py`.
"""

from __future__ import annotations

import numpy as np
import pytest

from components.value_types import RawEncoding, get


def encoding(name: str) -> RawEncoding:
    found = get(name).raw_encoding
    assert found is not None
    return found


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
