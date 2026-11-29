"""Build and run stage-engine plans from component instances and fake models.

Models come from a temporary catalog folder of model files, so they are real
declarations; their handles are `FakeHandle`s whose outputs are exact
functions of the input. `Capture` is an output that keeps what it was given,
for finals no format writes yet (a slide model's one score).
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from components import Output, Placement, Step, Validity, Value
from model_service.catalog import load_catalog
from model_service.catalog.models import Model
from model_service.pipeline_runner.engine import run_plan
from model_service.pipeline_runner.plan import PlanBuilder
from tests.components.helpers import FakeHandle
from tests.support.pipeline_catalog import REGISTRY, write


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from components import Chained, Destination, Grid, Items, RunContext
    from model_service.pipeline_runner.plan import Plan
    from model_service.pipeline_runner.streaming import Concurrency


class Capture(Output):
    """Keeps the one item of the final value, and writes its data as `.npy`.

    Attributes:
        item: The item the last run gave it.
        grid: The grid it was opened with.
    """

    name = "capture"
    takes: ClassVar[Value] = Value(None, "float32", None, "one")
    gives: ClassVar[Value] = Value(None, "float32", None, "one")

    def open(
        self, destination: Destination, value: Value, run: RunContext, grid: Grid | None
    ) -> None:
        self._path = destination.path("npy")
        self.item: Items | None = None
        self.grid = grid

    def add(self, items: Items) -> None:
        self.item = items

    def close(self) -> Path:
        assert self.item is not None
        np.save(self._path, np.asarray(self.item.values[0]))
        return self._path


class Failing(Output):
    """An output whose file cannot be finished."""

    name = "failing"
    takes: ClassVar[Value] = Value(None, "float32", None, "one")
    gives: ClassVar[Value] = Value(None, "float32", None, "one")

    def open(
        self, destination: Destination, value: Value, run: RunContext, grid: Grid | None
    ) -> None:
        pass

    def add(self, items: Items) -> None:
        pass

    def close(self) -> Path:
        raise RuntimeError("the second output cannot be written")


class Narrow(Step):
    """A step that narrows the band of the slide with a yes/no raster.

    Attributes:
        given: The band it gave last.
    """

    name = "narrow"
    takes: ClassVar[Value] = Value("slide", "object", (), "one")
    gives: ClassVar[Value] = Value(None, "object", (), "one")

    @classmethod
    def by(cls, pixels: NDArray[np.bool_], placement: Placement) -> Narrow:
        """A step adding the raster to the band it is given."""
        step = cls.from_options({})
        step.pixels, step.placement = pixels, placement
        step.given = Validity()
        return step

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return values

    def map(self, items: Items, run: RunContext) -> Items:
        self.given = items.validity.narrow_raster(self.pixels, self.placement)
        return items.with_validity(self.given)


class Probe(Step):
    """A step that gives its items on and notes the band and keys it saw.

    Attributes:
        seen: The band of each batch it was given.
        keys: Every key it was given.
    """

    name = "probe"
    takes: ClassVar[Value] = Value(None, "float32", None)
    gives: ClassVar[Value] = Value(None, "float32", None)

    @classmethod
    def new(cls) -> Probe:
        """A probe that has seen nothing."""
        probe = cls.from_options({})
        probe.seen, probe.keys = [], []
        return probe

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return values

    def map(self, items: Items, run: RunContext) -> Items:
        self.seen.append(items.validity)
        self.keys.extend(items.keys)
        return items


def load_models(root: Path, files: Mapping[str, str]) -> dict[str, Model]:
    """Resolve model files, written under `root`, into models.

    Args:
        root: A folder to use as the catalog.
        files: Model file text by model ID; `model_file()` makes it.

    Returns:
        The models by ID.
    """
    for model_id, text in files.items():
        write(root, f"models/{model_id}.yaml", text)
    return dict(load_catalog(root, registry=REGISTRY).models)


def handle(compute: Callable[[np.ndarray], np.ndarray]) -> FakeHandle:
    """A model handle computing `compute` of each item."""
    return FakeHandle(compute, "digest")


def build(
    steps: Sequence[Chained | Model],
    outputs: Mapping[str, Chained],
    handles: Mapping[str, Any] | None = None,
) -> Plan:
    """A plan of steps (components and models) and named outputs.

    Args:
        steps: Components and models, in order.
        outputs: Output name to its component.
        handles: Handle by model ID, for the models among the steps.

    Returns:
        The plan, to run once.
    """
    builder = PlanBuilder(handles or {}, "test")
    for step in steps:
        if isinstance(step, Model):
            builder.add_model(step)
        else:
            builder.add(step)
    for name, component in outputs.items():
        builder.output(name, component)
    return builder.build()


def run(
    plan: Plan,
    slide: Path,
    out: Path,
    *,
    inputs: Mapping[str, Path] | None = None,
    **options: Any,
) -> dict[str, Path]:
    """Run a plan on a slide, writing each output as `<out>/<name>`.

    Args:
        plan: The plan.
        slide: The slide's path.
        out: A folder for the outputs.
        inputs: More inputs by name.
        **options: `concurrency` and `report_progress`.

    Returns:
        Output name to its written file.
    """
    destinations = {name: out / name for name in plan.output_names}
    concurrency: Concurrency | None = options.pop("concurrency", None)
    kwargs = {} if concurrency is None else {"concurrency": concurrency}
    return asyncio.run(
        run_plan(
            plan, {"slide": slide, **(inputs or {})}, destinations, **kwargs, **options
        )
    )
