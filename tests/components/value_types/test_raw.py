"""Raw route encodings: how a value replies.

Bodies and replies of images, scores and embeddings are pinned end to end by
`tests/model_host/test_raw_replies.py`.
"""

from __future__ import annotations

import numpy as np

from components.value_types import RawEncoding, get


def encoding(name: str) -> RawEncoding:
    found = get(name).raw_encoding
    assert found is not None
    return found


def test_a_value_replies_as_json() -> None:
    assert encoding("value").reply(np.float32(0.5), {}).content == b"0.5"
    assert encoding("value").reply(np.array([True]), {}).content == b"true"
