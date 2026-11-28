"""`scores`: float score maps, shaped (channels, height, width)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from model_service.value_types.declaration import ValueType, array_problem
from model_service.value_types.raw import JsonEncoding, RawEncoding


if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np

    from model_service.value_types.raw import RawReply


def check(data: object) -> str | None:
    """Check one item is a floating-point array of channels, height and width.

    Args:
        data: One item's data.

    Returns:
        A sentence, or None.
    """
    return array_problem(data, "scores", "floating", (3,))


class ScoresEncoding(RawEncoding):
    """One score per tile as a JSON float, a score map as LZ4 bytes."""

    def reply(self, output: np.ndarray, headers: Mapping[str, str]) -> RawReply:
        """Write a single score as JSON, a map as its compressed bytes.

        Args:
            output: One tile's scores, `(channels, height, width)`.
            headers: The request headers, lowercase names.

        Returns:
            The reply.
        """
        if output.size == 1:
            return JsonEncoding().reply(output, headers)
        return super().reply(output, headers)


VALUE_TYPE = ValueType(
    name="scores",
    description=(
        "Float score maps, shaped (channels, height, width); a gathered map "
        "also has a `scored` mask of the cells any tile covered."
    ),
    check=check,
    fields=("scored",),
    format="score_grid",
    raw_encoding=ScoresEncoding(),
)
