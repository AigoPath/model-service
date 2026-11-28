"""`scores`: float score maps, shaped (channels, height, width)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from model_service.formats import score_grid
from model_service.value_types.declaration import ValueType, array_problem
from model_service.value_types.raw import JsonEncoding, RawEncoding


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from components import Items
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


def write(path: Path, item: Items) -> None:
    """Write a score map as a `score_grid` file.

    The map's geometry comes from its placement and metadata: `level_mpp` is
    required; `cell_size` (level pixels per cell, exactly as stored) defaults
    to the placement's scale inverted, and `scored` to every cell.

    Args:
        path: The file to write.
        item: One score map `(channels, rows, columns)`.

    Raises:
        ValueError: If the item has no `level_mpp`.
    """
    placement = item.placements[0]
    values = np.asarray(item.values[0], dtype=np.float32)
    if "level_mpp" not in item.meta:
        raise ValueError(
            "a score map needs the `level_mpp` metadata to be written as a "
            "score grid; `stitch` and `read_level` set it"
        )
    mpp_x, mpp_y = item.meta["level_mpp"]
    score_grid.write(
        path,
        score_grid.ScoreGrid(
            values=values,
            scored=item.meta.get("scored", np.ones(values.shape[1:], bool)),
            level=placement.level,
            level_size=(placement.width, placement.height),
            cell_size=float(item.meta.get("cell_size", 1 / placement.scale)),
            mpp=(float(mpp_x), float(mpp_y)),
        ),
    )


VALUE_TYPE = ValueType(
    name="scores",
    description=(
        "Float score maps, shaped (channels, height, width); a gathered map "
        "also has a `scored` mask of the cells any tile covered, its "
        "`cell_size` in level pixels and the level's `level_mpp`."
    ),
    check=check,
    fields=("scored", "cell_size", "level_mpp"),
    format="score_grid",
    raw_encoding=ScoresEncoding(),
    writer=write,
)
