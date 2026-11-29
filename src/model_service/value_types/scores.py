"""`scores`: float score maps, shaped (channels, height, width)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from model_service.formats import score_grid
from model_service.value_types.declaration import ValueType
from model_service.value_types.raw import JsonEncoding, RawEncoding


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from components import Items
    from model_service.value_types.raw import RawReply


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


def write(path: Path, item: Items) -> None:
    """Write a score map as a `score_grid` file.

    The map's geometry comes from its placement: the level, its size and
    resolution, and the cell size as the placement's scale inverted. Cells
    the item does not mark as scored are stored unscored; a map without a
    `scored` mask has every cell scored.

    Args:
        path: The file to write.
        item: One score map `(channels, rows, columns)`.
    """
    (placement,) = item.placements
    values = np.asarray(item.values[0], dtype=np.float32)
    score_grid.write(
        path,
        score_grid.ScoreGrid(
            values=values,
            scored=np.asarray(item.scored_cells()),
            level=placement.level,
            level_size=placement.level_size,
            cell_size=1 / placement.scale,
            mpp=placement.level_mpp,
        ),
    )


VALUE_TYPE = ValueType(
    name="scores",
    description=(
        "Float score maps, shaped (channels, height, width); a gathered map "
        "also has a `scored` mask of the cells any tile covered."
    ),
    format="score_grid",
    raw_encoding=ScoresEncoding(),
    writer=write,
)
