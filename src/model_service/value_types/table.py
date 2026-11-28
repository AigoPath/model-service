"""`table`: stacked rows with their placements, in a total order."""

from __future__ import annotations

from typing import TYPE_CHECKING

from model_service.formats import embedding_table
from model_service.value_types.declaration import ValueType, array_problem
from model_service.value_types.raw import RawEncoding


if TYPE_CHECKING:
    from pathlib import Path

    from components import Items


# Rows are appended in chunks so a table backed by a memory map is never read whole.
CHUNK_ROWS = 4096


def check(data: object) -> str | None:
    """Check the table is a floating-point array with rows first.

    Args:
        data: The table's data.

    Returns:
        A sentence, or None.
    """
    return array_problem(data, "table", "floating", (2, 3))


def write(path: Path, item: Items) -> None:
    """Write a table as an `embedding_table` file.

    The header comes from the metadata `stack` leaves on its result: the
    split's `grid` (in the cut item's pixels, which are level pixels unless a
    map was cut), `model_id` and `summary_names`; `coordinates` are the rows'
    tile corners on the level.

    Args:
        path: The file to write.
        item: One table `(rows, dim)` or `(rows, summaries, dim)`.

    Raises:
        ValueError: If the item lacks one of those.
    """
    needed = ("grid", "model_id", "summary_names", "coordinates")
    if missing := [name for name in needed if name not in item.meta]:
        raise ValueError(
            f"a table needs the {', '.join(f'`{m}`' for m in missing)} metadata "
            "to be written as an embedding table; `stack` sets it"
        )
    grid = item.meta["grid"]
    width, height = grid.in_level(grid.extent)
    header = embedding_table.Header(
        model_id=item.meta["model_id"],
        summary_names=tuple(item.meta["summary_names"]),
        slide_level=grid.level,
        level_downsample=grid.downsample,
        slide_width=width,
        slide_height=height,
        mpp_x=grid.level_mpp[0],
        mpp_y=grid.level_mpp[1],
        model_mpp=grid.mpp,
        tile_size=grid.in_level(grid.tile_extent)[0],
        stride=grid.in_level(grid.stride)[0],
    )
    rows, coordinates = item.values[0], item.meta["coordinates"]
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
    check=check,
    fields=("model_id", "summary_names", "coordinates", "grid"),
    format="embedding_table",
    raw_encoding=RawEncoding(),
    writer=write,
)
