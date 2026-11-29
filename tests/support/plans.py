"""Build and run stage-engine plans from component instances and fake models.

Models come from a temporary catalog folder of model files, so they are real
declarations; their handles are `FakeHandle`s whose outputs are exact
functions of the input.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from components import Placement, Step, Validity, Value
from model_service.catalog import chain, load_catalog
from model_service.catalog.context import ResolveContext
from model_service.catalog.errors import CatalogInvalid
from model_service.catalog.models import Model
from model_service.catalog.pipelines import (
    ComponentStep,
    ModelStep,
    Pipeline,
    output,
)
from model_service.pipeline_runner.engine import run_plan
from model_service.pipeline_runner.plan import compile_plan
from tests.components.helpers import FakeHandle
from tests.support.pipeline_catalog import REGISTRY, write


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from components import Chained, Items, RunContext
    from model_service.pipeline_runner.plan import Plan
    from model_service.pipeline_runner.streaming import Concurrency


class Narrow(Step):
    """A step that narrows the band of the slide with a yes/no raster.

    A plan keeps this instance, so the test can read what it saw.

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

    def fresh(self) -> Narrow:
        return self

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

    def fresh(self) -> Probe:
        return self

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
    steps: Sequence[Chained | Model], handles: Mapping[str, Any] | None = None
) -> Plan:
    """A plan of steps (components and models), checked as a pipeline file is.

    Args:
        steps: Components and models, in order; the last gives the output.
        handles: Handle by model ID, for the models among the steps.

    Returns:
        The plan, to run once.

    Raises:
        CatalogInvalid: If the steps do not form a chain ending in a file.
    """
    wrapped = tuple(
        ModelStep(s) if isinstance(s, Model) else ComponentStep(s) for s in steps
    )
    ctx = ResolveContext(REGISTRY, lambda _: "test.yaml", "test")
    walk = chain.follow(
        ctx, chain.End(chain.SLIDE, "the run's slide"), "steps", wrapped
    )
    checked = output.check(ctx, "output", walk.end) if walk else None
    if walk is None or checked is None:
        raise CatalogInvalid(ctx.errors)
    pipeline = Pipeline(
        id="test",
        summary="",
        parameters={},
        steps=wrapped,
        links=walk.links,
        output=checked,
        inputs={"slide": True},
        declaration={},
        reload=lambda _: pipeline,
    )
    return compile_plan(pipeline, handles or {})


def run(
    plan: Plan,
    slide: Path,
    out: Path,
    *,
    inputs: Mapping[str, Path] | None = None,
    **options: Any,
) -> Path:
    """Run a plan on a slide, writing its output as `<out>/output`.

    Args:
        plan: The plan.
        slide: The slide's path.
        out: A folder for the output.
        inputs: More inputs by name.
        **options: `concurrency` and `report_progress`.

    Returns:
        The written file.
    """
    concurrency: Concurrency | None = options.pop("concurrency", None)
    kwargs = {} if concurrency is None else {"concurrency": concurrency}
    return asyncio.run(
        run_plan(
            plan,
            {"slide": slide, **(inputs or {})},
            out / "output",
            **kwargs,
            **options,
        )
    )
