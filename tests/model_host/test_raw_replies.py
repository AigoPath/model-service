"""The raw route's bytes and headers, pinned against replies captured before the host was refactored."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tests.support.raw_replies import CASES, FIXTURES, Case, reply


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_a_raw_reply_matches_its_captured_bytes_media_type_and_headers(
    case: Case,
) -> None:
    folder = FIXTURES / case.name
    pixels = np.load(folder / "tile.npy")
    stored = json.loads((folder / "reply.json").read_text())

    answered = reply(case, pixels)

    assert answered.content == (folder / "content.bin").read_bytes()
    assert (answered.media_type, answered.headers) == (
        stored["media_type"],
        stored["headers"],
    )
