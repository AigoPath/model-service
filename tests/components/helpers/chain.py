"""Conformance of the kinds that sit in a pipeline's chain: split, gather and output.

A split cuts the run's fake slide (or a fake item of what it takes) and its
pieces must fit what it gives. A gather and an output run on fake items placed
on a 256 x 256 level, with no batch and with some, and a gather's result is one
item that fits what it gives.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from shapely import box

from components import (
    Destination,
    Gather,
    Grid,
    Items,
    Output,
    Placement,
    RunContext,
    Split,
    Value,
)
from components._kinds.run_context import TISSUE_MASK
from model_service.formats import regions
from model_service.formats.regions import Region
from model_service.value_types import VALUE_TYPES
from tests.components.helpers.running import fake_values
from tests.components.helpers.slides import fake_slide, mask_file


if TYPE_CHECKING:
    from pathlib import Path

    from components import Chained, Cut


FAKE_GRID = Grid(
    level=0,
    extent=(256, 256),
    tile_extent=(64, 64),
    stride=(32, 32),
    mpp=0.5,
    downsample=1.0,
    level_mpp=(0.5, 0.5),
)
FAKE_META: dict[str, Any] = {
    "model_id": "fake",
    "summary_names": ("tile",),
    "cell_size": 1.0,
    "level_mpp": (0.5, 0.5),
}


def declared_reads(component: Chained) -> list[str]:
    """What a component says it reads from the run, checked.

    Args:
        component: A chained component built from its example options.

    Returns:
        What failed.
    """
    failures = []
    inputs = component.inputs()
    if not all(isinstance(k, str) and isinstance(v, bool) for k, v in inputs.items()):
        failures.append(f"inputs() returned {inputs!r}, not input names and flags")
    return failures


def fake_inputs(component: Chained, work_dir: Path) -> dict[str, Path]:
    """The slide and every input the component requires, as files.

    Args:
        component: A chained component built from its example options.
        work_dir: An empty directory for the files.

    Returns:
        Input paths by name: `slide`, and a regions file or a mask file for
        each required input the component names.
    """
    inputs = {"slide": fake_slide(work_dir / "slide.tiff")}
    for name, required in component.inputs().items():
        if not required:
            continue
        if name == TISSUE_MASK:
            inputs[name] = mask_file(work_dir / f"{name}.tiff", np.ones((64, 64), bool))
        else:
            inputs[name] = work_dir / f"{name}.geojson"
            regions.write(inputs[name], (Region("all", box(0, 0, 256, 256)),))
    return inputs


def known(value: Value) -> Value:
    """A resolved value with every unknown size set to 1, as `fake_values` does.

    Args:
        value: A resolved declaration.

    Returns:
        The value with a number for every size.
    """
    shape = value.shape if value.shape is not None else (None,)
    return Value(
        value.type,
        value.dtype,
        tuple(d if isinstance(d, int) else 1 for d in shape),
        value.count,
        value.resolution,
    )


def fake_items(value: Value, count: int, first: int = 0) -> Items:
    """Items of a declared value, placed side by side on a fake level.

    Args:
        value: A declaration with every size known.
        count: How many items.
        first: The index of the first item, so later batches follow earlier ones.

    Returns:
        The items, keyed `(0, 8 i)` from `i = first`, with the metadata their
        type declares.
    """
    fields = VALUE_TYPES[value.type].fields if value.type in VALUE_TYPES else ()
    meta = {name: FAKE_META[name] for name in fields if name in FAKE_META}
    if "scored" in fields:
        meta["scored"] = np.ones((value.shape or (1, 1, 1))[1:], bool)
    indices = range(first, first + count)
    return Items(
        tuple((0, 8 * i) for i in indices),
        fake_values(value, count),
        tuple(Placement(0, 8 * i, 0, 64, 64, 1.0) for i in indices),
        meta,
    )


def split(component: Split, work_dir: Path) -> list[str]:
    """Check a split cuts an item into pieces that fit what it gives.

    Args:
        component: The split, built from its example options.
        work_dir: An empty directory for the fake slide and regions.

    Returns:
        What failed.
    """
    inputs = fake_inputs(component, work_dir)
    taken = known(component.takes.resolve(component.options))
    contract = component.link(taken)
    failures = []
    if contract.refusal is not None:
        failures.append(f"refuses its own example: {contract.refusal}")
    if not contract.takes.fits(taken):
        failures.append(f"link({taken}) takes {contract.takes}, which does not fit it")
    if failures:
        return failures
    with RunContext(work_dir / "run", inputs) as run:
        item = (
            run.slide_item()
            if taken.type == "slide"
            else Items.one(
                fake_values(taken, 1)[0], Placement(0, 0, 0, 256, 256, 1.0), key=(5,)
            )
        )
        with component.cut(item, taken, run) as cut:
            return _cut(component, cut, item, contract.gives, taken)


def _cut(
    component: Split, cut: Cut, item: Items, gives: Value, taken: Value
) -> list[str]:
    """Check an open cut: its grid, keys and loaded items.

    Args:
        component: The split.
        cut: The open cut.
        item: The item cut.
        gives: What the split gives, with the sizes the link knows.
        taken: What the item is declared as.

    Returns:
        What failed.
    """
    failures = []
    if not isinstance(cut.grid, Grid):
        failures.append(f"cut.grid is a {type(cut.grid).__name__}, not a Grid")
    elif cut.grid.parent != item.keys[0]:
        failures.append(f"grid.parent is {cut.grid.parent}, not the item's key")
    keys = list(cut.keys)
    parent = item.keys[0]
    if not keys:
        failures.append("cut no positions; a split gives at least one key")
    if any(not isinstance(k, tuple) or k[: len(parent)] != parent for k in keys):
        failures.append("every key is a tuple that starts with the cut item's key")
    if len(set(keys)) != len(keys):
        failures.append("a key appears twice")
    if keys != sorted(keys):
        failures.append("keys are not in order; a split lists them row by row")
    loaded = cut.load(keys)
    if not isinstance(loaded, Items):
        return [*failures, f"load returned {type(loaded).__name__}, not Items"]
    if not set(loaded.keys) <= set(keys):
        failures.append("load returned items for keys it was not asked for")
    if list(loaded.keys) != [k for k in keys if k in set(loaded.keys)]:
        failures.append("load returned items out of key order")
    failures += _fits(gives, loaded.values, "gives")
    empty = cut.load([])
    if len(empty) != 0:
        failures.append(f"load([]) returned {len(empty)} items")
    return failures


def _fits(declared: Value, values: np.ndarray, what: str) -> list[str]:
    """Check items' data fits a declaration and its value type.

    Args:
        declared: The declared value.
        values: One item's data per row.
        what: Which declaration, e.g. `gives`.

    Returns:
        What failed.
    """
    have = Value(None, str(values.dtype), tuple(values.shape[1:]))
    loose = Value(declared.type, declared.dtype, declared.shape, "many")
    if not loose.fits(have):
        return [f"{what} is declared as {loose}, but the values are {have}"]
    if declared.type is None or declared.type not in VALUE_TYPES:
        return []
    check = VALUE_TYPES[declared.type].check
    return [f"{what}: {problem}" for item in values if (problem := check(item))][:1]


def gather(component: Gather, work_dir: Path) -> list[str]:
    """Check a gather collects items into one that fits what it gives.

    Args:
        component: The gather, built from its example options.
        work_dir: An empty directory.

    Returns:
        What failed.
    """
    taken = known(component.takes.resolve(component.options))
    contract = component.link(taken)
    failures = []
    if not contract.takes.fits(taken):
        failures.append(f"link({taken}) takes {contract.takes}, which does not fit it")
    if not isinstance(component.ordered, bool):
        failures.append("ordered must be True or False")
    if failures:
        return failures
    gives = contract.gives.given(contract.takes, taken)
    for label, batches in (("an empty batch", 0), ("two batches", 2)):
        with RunContext(work_dir, {}) as run:
            component.open(FAKE_GRID, taken, run)
            component.add(fake_items(taken, 0))
            for batch in range(batches):
                component.add(fake_items(taken, 2, 2 * batch))
            result = component.close()
            try:
                failures += [f"{label}: {f}" for f in _result(result, gives)]
            finally:
                component.release()
    with RunContext(work_dir, {}) as run:
        component.open(FAKE_GRID, taken, run)
        component.add(fake_items(taken, 2))
        component.abort()
    return failures


def _result(result: Items, gives: Value) -> list[str]:
    """Check a gather's result is one placed item that fits.

    Args:
        result: What `close` returned.
        gives: What the gather gives, with the sizes the link knows.

    Returns:
        What failed.
    """
    if not isinstance(result, Items):
        return [f"close returned {type(result).__name__}, not Items"]
    if len(result) != 1:
        return [f"close returned {len(result)} items; a gather gives one"]
    failures = []
    if result.keys[0] != FAKE_GRID.parent:
        failures.append(f"the result's key is {result.keys[0]}, not grid.parent")
    failures += _fits(gives, result.values, "gives")
    return failures


def output(component: Output, work_dir: Path) -> list[str]:
    """Check an output writes an artifact with no items and with some.

    A value of one item always has its item, so an output that takes one is
    checked with an item only.

    Args:
        component: The output, built from its example options.
        work_dir: An empty directory.

    Returns:
        What failed.
    """
    taken = known(component.takes.resolve(component.options))
    contract = component.link(taken)
    if not contract.takes.fits(taken):
        return [f"link({taken}) takes {contract.takes}, which does not fit it"]
    grid = FAKE_GRID if taken.count == "many" else None
    failures = []
    scenarios = (
        (("some items", 1),)
        if taken.count == "one"
        else (("no items", 0), ("some items", 1))
    )
    for label, batches in scenarios:
        directory = work_dir / label.replace(" ", "-")
        directory.mkdir(parents=True)
        with RunContext(
            directory, {"slide": fake_slide(directory / "slide.tiff")}
        ) as run:
            component.open(Destination("out", directory), taken, run, grid)
            for _ in range(batches):
                component.add(fake_items(taken, 1 if taken.count == "one" else 2))
            path = component.close()
        if not path.exists():
            failures.append(f"wrote no artifact for {label} ({path} is missing)")
        elif path.parent != directory:
            failures.append(f"wrote {path}, outside its destination {directory}")
    return failures
