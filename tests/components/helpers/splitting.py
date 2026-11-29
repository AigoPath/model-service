"""Run a split on one item, the way the pipeline runner would."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from components import Items, RunContext, Value


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from components import Grid, Key, Split, Step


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
    narrowing: Sequence[Step] = (),
) -> SplitRun:
    """Cut an item and load every position at once.

    Args:
        split: The split.
        inputs: The run's inputs by name; `slide` is required.
        work_dir: The run's directory.
        item: The item to cut; by default the run's slide.
        value: What `item` is declared as.
        narrowing: Steps to map the item through first, as the pipeline runner
            would, e.g. `tissue_otsu`.

    Returns:
        The grid, the keys and the items loaded.
    """
    with RunContext(work_dir, inputs) as run:
        cut_item = run.slide_item() if item is None else item
        for step in narrowing:
            cut_item = step.map(cut_item, run)
        with split.cut(cut_item, value, run) as cut:
            keys = list(cut.keys)
            return SplitRun(cut.grid, keys, cut.load(keys))
