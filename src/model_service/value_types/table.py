"""`table`: stacked rows with their placements, in a total order."""

from __future__ import annotations

from typing import TYPE_CHECKING

from model_service.formats import embedding_table
from model_service.value_types.declaration import ValueType
from model_service.value_types.raw import RawEncoding


if TYPE_CHECKING:
    from pathlib import Path

    from components import Items


# Rows are appended in chunks so a table backed by a memory map is never read whole.
CHUNK_ROWS = 4096


def write(path: Path, item: Items) -> None:
    """Write a table as an `embedding_table` file.

    The header comes from what `stack` leaves on its result: the producing
    model, and the `Rows`, whose grid is in the cut item's pixels (level
    pixels unless a map was cut) and whose coordinates are the rows' tile
    corners on the level.

    Args:
        path: The file to write.
        item: One table `(rows, dim)` or `(rows, summaries, dim)`.

    Raises:
        ValueError: If the item names no producer or no rows.
    """
    if item.producer is None or item.rows is None:
        raise ValueError(
            "a table needs its producing model and its rows to be written as an "
            "embedding table; `stack` sets them"
        )
    grid = item.rows.grid
    level = grid.source
    header = embedding_table.Header(
        model_id=item.producer.model_id,
        summary_names=item.producer.summary_names,
        slide_level=level.level,
        level_downsample=level.downsample,
        slide_width=level.width,
        slide_height=level.height,
        mpp_x=level.level_mpp[0],
        mpp_y=level.level_mpp[1],
        model_mpp=grid.mpp,
        tile_size=grid.in_level(grid.tile_extent)[0],
        stride=grid.in_level(grid.stride)[0],
    )
    rows, coordinates = item.values[0], item.rows.coordinates
    with embedding_table.TableWriter(path, header) as writer:
        for start in range(0, len(coordinates), CHUNK_ROWS):
            chunk = slice(start, start + CHUNK_ROWS)
            writer.append(coordinates[chunk], rows[chunk])
        writer.close()


VALUE_TYPE = ValueType(
    name="table",
    description=(
        "Stacked rows (rows, dim) or (rows, summaries, dim), each with its "
        "placement, in key order."
    ),
    format="embedding_table",
    raw_encoding=RawEncoding(),
    writer=write,
)
