"""Every registered component passes its kind's conformance suite.

The repo's registry is checked as it grows; the test-only components prove the
suites pass on components that behave, and the broken ones below prove they
catch the mistakes they exist for. A loader or runtime without an entry in
`helpers/offline.py` is skipped by name after its declaration passes.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pytest
from pydantic import Field

from components import (
    Commit,
    Cut,
    Destination,
    EmpaiaInput,
    EmpaiaOutput,
    Gather,
    Grid,
    InputConverter,
    Items,
    Loader,
    Options,
    Output,
    Placement,
    Publisher,
    Runtime,
    Sink,
    Split,
    Step,
    Value,
)
from model_service.registry import Registry, default_registry
from tests.components.helpers import conformance


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from components import (
        Batch,
        BatchFunction,
        Component,
        Key,
        RunContext,
        RuntimeContext,
    )


COMPONENTS = [*default_registry(), *Registry.scan("tests.support.components")]


@pytest.mark.parametrize(
    "component", COMPONENTS, ids=[f"{c.__module__}:{c.name}" for c in COMPONENTS]
)
def test_the_component_conforms(component: type[Component], tmp_path: Path) -> None:
    assert conformance.check(component, tmp_path) == []
    if conformance.declaration_only(component):
        pytest.skip(
            f"{component.kind} `{component.name}` has no entry in "
            "tests/components/helpers/offline.py; only its declaration was checked"
        )


class _ChannelsOptions(Options):
    channels: int = Field(2, description="Channels to add.")


class DropsItems(Step):
    """Broken step: loses the last item."""

    name = "drops_items"
    takes: ClassVar[Value] = Value("scores", "float32", (1, 1, 1))
    gives: ClassVar[Value] = Value("scores", "float32", (1, 1, 1))

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return values[:-1]


class IgnoresItsOption(Step):
    """Broken step: declares `channels` channels but always gives one."""

    name = "ignores_its_option"
    Options = _ChannelsOptions
    takes: ClassVar[Value] = Value("scores", "float32", (1, 1, 1))
    gives: ClassVar[Value] = Value("scores", "float32", ("channels", 1, 1))

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return values


class DeclaresUnknownType(Step):
    """Broken step: takes a value type no module declares."""

    name = "declares_unknown_type"
    takes: ClassVar[Value] = Value("sparkle", "float32", None)
    gives: ClassVar[Value] = Value(None, "float32", None)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return values


class GivesGrayImages(Step):
    """Broken step: declares `image` values of one channel."""

    name = "gives_gray_images"
    takes: ClassVar[Value] = Value(None, "uint8", (1, 1, 1))
    gives: ClassVar[Value] = Value("image", "uint8", (1, 1, 1))

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return values


class FailsWhenEmpty(Sink):
    """Broken sink: writes nothing when no item came."""

    name = "fails_when_empty"
    format = "none"
    takes: ClassVar[Value] = Value(None, "float32", None)
    example_options: ClassVar[dict[str, Any]] = {"output": "x"}

    def open(self, frame: dict[str, Any], run: Any) -> None:
        self.path = run.work_dir / "out.npy"
        self.parts: list[np.ndarray] = []

    def add(self, batch: Batch) -> None:
        self.parts.append(np.zeros(1))

    def close(self) -> Path:
        if self.parts:
            np.save(self.path, np.concatenate(self.parts))
        return self.path


class _UndescribedOptions(Options):
    factor: float = 1.0


class Undocumented(Step):
    name = "undocumented"
    Options = _UndescribedOptions
    takes: ClassVar[Value] = Value(None, "float32", None)
    gives: ClassVar[Value] = Value(None, "float32", None)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return values


class _PathOptions(Options):
    path: str = Field(description="The weights file.")


class LosesItsWeights(Loader):
    """Broken loader: fetches to a path that isn't there, and names no revision."""

    name = "loses_its_weights"
    Options = _PathOptions
    example_options: ClassVar[dict[str, Any]] = {"path": "/weights.bin"}

    def fetch(self, cache_dir: Path) -> Path:
        return cache_dir / "never-written.bin"

    def revision(self) -> str:
        return ""


class LosesARow(Runtime):
    """Broken runtime: its batch function drops the last tile."""

    name = "loses_a_row"

    def load(self, path: Path, context: RuntimeContext) -> BatchFunction:
        return lambda batch: np.zeros((len(batch) - 1, 1), dtype=np.float32)


class Untyped(InputConverter):
    """Broken converter: its EAD entry has no type."""

    name = "untyped"
    ead_type = "string"
    gives_file = False

    def io_fragment(self, item: EmpaiaInput) -> dict[str, Any]:
        return {"description": "no type"}

    async def materialize(
        self, gateway: Any, item: EmpaiaInput, directory: Path
    ) -> Any:
        return await gateway.get_input_data(item.name)


class PostsTooEarly(Publisher):
    """Broken publisher: posts during prepare, so a later failure can't undo it."""

    name = "posts_too_early"
    reads_format = "value"
    emits = frozenset({"float"})
    example_options: ClassVar[dict[str, Any]] = {"type": "float"}

    def io_fragment(self, item: EmpaiaOutput) -> dict[str, Any]:
        return {"type": "float"}

    async def prepare(
        self, gateway: Any, item: EmpaiaOutput, artifact: Path, media_type: str
    ) -> Commit:
        await gateway.post_output(item.name, {})

        async def commit() -> None:
            pass

        return commit


class WrongSizedTiles(Split):
    """Broken split: its tiles are 3 px wide, not the 4 it gives, and it lists keys backwards."""

    name = "wrong_sized_tiles"
    takes: ClassVar[Value] = Value("slide", "object", (), "one")
    gives: ClassVar[Value] = Value("image", "uint8", (3, 4, 4))

    @contextmanager
    def cut(self, item: Items, value: Value, run: RunContext) -> Iterator[Cut]:
        grid = Grid(
            0, (8, 8), (4, 4), (4, 4), 0.5, 1.0, (0.5, 0.5), parent=item.keys[0]
        )
        keys = [(0, 4), (0, 0)]

        def load(chosen: Sequence[Key]) -> Items:
            return Items(
                tuple(chosen),
                np.zeros((len(chosen), 3, 4, 3), np.uint8),
                tuple(Placement(0, k[-1], k[-2], 4, 4, 1.0) for k in chosen),
            )

        yield Cut(grid, keys, load)


class GathersTwo(Gather):
    """Broken gather: its result is one item per batch."""

    name = "gathers_two"
    takes: ClassVar[Value] = Value("scores", "float32", (1, 1, 1))
    gives: ClassVar[Value] = Value("scores", "float32", (1, 1, 1), "one")

    def open(self, grid: Grid, value: Value, run: RunContext) -> None:
        self.parts: list[np.ndarray] = []

    def add(self, items: Items) -> None:
        self.parts.extend(items.values)

    def close(self) -> Items:
        values = np.zeros((2, 1, 1, 1), np.float32)
        placement = Placement(0, 0, 0, 1, 1, 1.0)
        return Items(((), ()), values, (placement, placement))


class WritesElsewhere(Output):
    """Broken output: writes beside its destination, not in it."""

    name = "writes_elsewhere"
    takes: ClassVar[Value] = Value("scores", "float32", (1, 1, 1), "one")
    gives: ClassVar[Value] = Value("value", "float64", (), "one")

    def open(
        self, destination: Destination, value: Value, run: RunContext, grid: Grid | None
    ) -> None:
        self.path = destination.directory.parent / "stray.json"

    def add(self, items: Items) -> None:
        pass

    def close(self) -> Path:
        self.path.write_text("{}")
        return self.path


@pytest.mark.parametrize(
    ("component", "failure"),
    [
        (
            WrongSizedTiles,
            "split `wrong_sized_tiles`: keys are not in order",
        ),
        (
            WrongSizedTiles,
            "split `wrong_sized_tiles`: gives is declared as image uint8[3,4,4], "
            "but the values are uint8[3,4,3]",
        ),
        (GathersTwo, "gather `gathers_two`: an empty batch: close returned 2 items"),
        (
            WritesElsewhere,
            "output `writes_elsewhere`: wrote ",
        ),
        (
            LosesItsWeights,
            "loader `loses_its_weights`: revision() must return a non-empty string",
        ),
        (LosesItsWeights, "loader `loses_its_weights`: fetch returned "),
        (LosesARow, "runtime `loses_a_row`: the loaded function returned 1 rows for 2"),
        (Untyped, "converter `untyped`: io_fragment needs a string `type`"),
        (
            PostsTooEarly,
            "publisher `posts_too_early`: prepare wrote to EMPAIA (post_output)",
        ),
        (PostsTooEarly, "publisher `posts_too_early`: commit wrote nothing to EMPAIA"),
        (
            DropsItems,
            "step `drops_items`: gave 0 values for 1; a step keeps every item",
        ),
        (
            IgnoresItsOption,
            "step `ignores_its_option`: gives is declared as scores float32[2,1,1], but "
            "the values are float32[1,1,1]",
        ),
        (
            DeclaresUnknownType,
            "step `declares_unknown_type`: `takes` is the value type `sparkle`, "
            "which no module of model_service/value_types declares",
        ),
        (
            GivesGrayImages,
            "step `gives_gray_images`: gives: image data has 3 channels, got 1",
        ),
        (
            FailsWhenEmpty,
            "sink `fails_when_empty`: wrote no artifact for no items",
        ),
        (Undocumented, "step `undocumented`: needs a docstring"),
        (Undocumented, "step `undocumented`: option `factor` needs a description"),
    ],
)
def test_the_suite_catches_a_broken_component(
    component: type[Component], failure: str, tmp_path: Path
) -> None:
    failures = conformance.check(component, tmp_path)

    assert any(f.startswith(failure) for f in failures), failures


def test_a_step_must_declare_what_it_takes_and_gives() -> None:
    with pytest.raises(TypeError, match=r"Silent.gives must be a Value"):

        class Silent(Step):
            """Broken step: declares what it takes but not what it gives."""

            name = "silent"
            takes: ClassVar[Value] = Value(None, "float32", None)

            def __call__(self, values: np.ndarray) -> np.ndarray:
                return values
