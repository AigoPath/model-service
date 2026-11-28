"""Run a split on one item, the way the pipeline runner would."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from components import Items, RunContext, Value


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from components import Grid, Key, Split


SLIDE = Value("slide", "object", (), "one")


@dataclass(frozen=True)
class SplitRun:
    """What a split produced.

    Attributes:
        grid: How the item was cut.
        keys: Every position, in run order.
        items: The items loaded for all keys, after any the split dropped.
    """

    grid: Grid
    keys: list[Key]
    items: Items


def run_split(
    split: Split,
    inputs: Mapping[str, Path],
    work_dir: Path,
    item: Items | None = None,
    value: Value = SLIDE,
) -> SplitRun:
    """Cut an item and load every position at once.

    Args:
        split: The split.
        inputs: The run's inputs by name; `slide` is required.
        work_dir: The run's directory.
        item: The item to cut; by default the run's slide.
        value: What `item` is declared as.

    Returns:
        The grid, the keys and the items loaded.
    """
    with RunContext(work_dir, inputs) as run:
        cut_item = run.slide_item() if item is None else item
        with split.cut(cut_item, value, run) as cut:
            keys = list(cut.keys)
            return SplitRun(cut.grid, keys, cut.load(keys))
