"""A compiled plan: the stages of one run, each ended by a gather.

A pipeline is one chain through which a value flows: maps, splits and gathers
in a list. `compile_plan` cuts the list into stages at the gathers. A stage
starts from one item (the slide, or what the gather before it made) and maps
it. Then it either ends, or fans out: a split makes many items, the stage
streams them through more maps, and a gather ends it by making one again. A
stage has at most one split, because a split takes one item and the value
after it is many. The last stage has no fan when a model maps the whole slide
to one item; a gather that ends the list is not followed by an empty stage. The
final value is one item, which the engine writes in its value type's format.

The load-time walk (`chain.follow`) already checked every link and recorded
the value before it, so compiling only sorts the links by kind. It is the one
place that asks which kind a link is. A plan holds component instances, which
keep state while they run, so a plan is built for one run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from components import Gather, Split, Step
from model_service.catalog.pipelines import ComponentStep, ModelStep
from model_service.pipeline_runner.mappers import (
    ComponentMapper,
    Mapper,
    ModelMapper,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components import Producer, Value
    from model_service.catalog.pipelines import Pipeline
    from model_service.pipeline_runner.models import ModelHandle
    from model_service.value_types import ValueType


@dataclass(frozen=True)
class Fan:
    """Where a stage splits its item and gathers the pieces.

    Attributes:
        split: The split.
        cuts: The value it cuts, with every size the chain knows.
        after_split: Maps of each piece the split cut.
        gather: The gather that ends the stage.
        collects: The value it collects, with every size the chain knows.
    """

    split: Split
    cuts: Value
    after_split: tuple[Mapper, ...]
    gather: Gather
    collects: Value

    @property
    def batch_size(self) -> int:
        """The largest batch any model after the split wants in flight."""
        return max((m.batch_size for m in self.after_split), default=1)

    @property
    def producer(self) -> Producer | None:
        """The last model among the maps of each piece, named even when no piece is made."""
        producers = [m.producer for m in self.after_split if m.producer is not None]
        return producers[-1] if producers else None


@dataclass(frozen=True)
class Stage:
    """One stage: maps on the starting item, then a fan out and in, or the end.

    Attributes:
        before_split: Maps of the one starting item.
        fan: The split, its pieces' maps and the gather; None for the last
            stage when it maps one item throughout.
    """

    before_split: tuple[Mapper, ...] = ()
    fan: Fan | None = None


@dataclass(frozen=True)
class Plan:
    """What the engine runs.

    Attributes:
        name: What logs call the run.
        stages: The stages in order; at least one. Each but the last ends in a
            gather; the last does too when a gather ends the chain.
        kind: The value type of the final value, one item, which has a file
            format.
    """

    name: str
    stages: tuple[Stage, ...]
    kind: ValueType


def compile_plan(pipeline: Pipeline, handles: Mapping[str, ModelHandle]) -> Plan:
    """Cut a pipeline into stages, with a new instance of each component.

    Args:
        pipeline: The pipeline, loaded and checked.
        handles: Each model's handle by ID; one handle serves every step of
            that model.

    Returns:
        The plan, to run once.

    Raises:
        ValueError: If a model step has no handle.
    """
    missing = sorted(set(pipeline.models) - set(handles))
    if missing:
        raise ValueError(f"no handle for the models {missing}")
    stages: list[Stage] = []
    before: list[Mapper] = []
    after: list[Mapper] = []
    cut: tuple[Split, Value] | None = None
    for step, link in zip(pipeline.steps, pipeline.links, strict=True):
        mapper: Mapper
        match step:
            case ModelStep(model=model):
                mapper = ModelMapper(model, handles[model.id])
            case ComponentStep(component=component):
                match component.fresh():
                    case Split() as split:
                        cut = (split, link.incoming)
                        continue
                    case Gather() as gather if cut is not None:
                        fan = Fan(*cut, tuple(after), gather, link.incoming)
                        stages.append(Stage(tuple(before), fan))
                        before, after, cut = [], [], None
                        continue
                    case Step() as map_step:
                        mapper = ComponentMapper(map_step)
                    case other:
                        raise TypeError(f"{other.label} cannot sit in a chain here")
            case other_step:
                raise TypeError(f"{other_step!r} is not a pipeline step")
        (before if cut is None else after).append(mapper)
    if before:
        stages.append(Stage(tuple(before)))
    return Plan(pipeline.id, tuple(stages), pipeline.output.value_type)
