"""Conformance suites: what every component of a kind must do.

`check(component, work_dir)` runs the suite of the component's kind and
returns what failed, so a test asserts it is empty. The repo's tests run it
for every registered component; a newcomer's component is covered as soon as
it is in its folder.

Every kind: a docstring, a description on every option, valid
`example_options`, named sizes in what it gives that name an option or a
size it takes, and a `hint()` that answers.
Steps: keep every item and give the declared value.
Splits: cut an item into ordered, distinct keys under its key, and load items
that fit what they give.
Gathers: collect an empty batch and some batches into one item that fits what
they give, and abort cleanly.
Outputs: write an artifact in their destination with some items, and with
no items unless they take one item.
Sinks: read only context and frame fields a slide source gives, and write an
artifact with zero items and with some.
Sources: give the declared frame fields, and load the declared value and
context.
Loaders: name a revision, fetch a local weights file through their entry in
`offline.LOADERS` to a path that exists, and report the revision they promise.
Runtimes: load the tiny weights of their entry in `offline.RUNTIMES` into a
function that keeps the batch length, and report providers as strings.
A loader or runtime with no entry gets only its declaration checked;
`declaration_only` tells a test so it can say which.
Converters: give an EAD entry with a `type`, and materialise a fake job's
input as a file in their directory or as a JSON value, writing nothing.
Publishers: give an EAD entry of a type they emit; `prepare` on a sample file
writes nothing to the fake job, and its commit writes.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import ValidationError

from components import (
    Batch,
    Chained,
    EmpaiaInput,
    EmpaiaOutput,
    Gather,
    InputConverter,
    Loader,
    Output,
    Publisher,
    RunContext,
    Runtime,
    RuntimeContext,
    Sink,
    Source,
    Split,
    Step,
    Value,
)
from components._kinds.problems import Problem
from model_service.value_types import VALUE_TYPES
from tests.components.helpers import chain, offline
from tests.components.helpers.empaia import FakeGateway, sample_artifact
from tests.components.helpers.models import fake_model
from tests.components.helpers.running import fake_values, run_component
from tests.components.helpers.slides import fake_frame, fake_slide


if TYPE_CHECKING:
    from components._kinds.component import Component


def check(component: type[Component], work_dir: Path) -> list[str]:
    """Run the conformance suite of the component's kind.

    Args:
        component: A component class.
        work_dir: An empty directory for artifacts and fake inputs.

    Returns:
        One sentence per failed check; empty when the component conforms.
    """
    failures = _declaration(component)
    if not failures and not declaration_only(component):
        built = component.from_options(component.example_options)
        try:
            if isinstance(built, Chained):
                failures += chain.declared_reads(built)
            if isinstance(built, Step):
                failures += _step(built, work_dir)
            elif isinstance(built, Split):
                failures += chain.split(built, work_dir)
            elif isinstance(built, Gather):
                failures += chain.gather(built, work_dir)
            elif isinstance(built, Output):
                failures += chain.output(built, work_dir)
            elif isinstance(built, Sink):
                failures += _sink(component, work_dir)
            elif isinstance(built, Source):
                failures += _source(built, work_dir)
            elif isinstance(built, Loader):
                failures += _loader(built, work_dir)
            elif isinstance(built, Runtime):
                failures += _runtime(built, work_dir)
            elif isinstance(built, InputConverter):
                failures += _converter(built, work_dir)
            elif isinstance(built, Publisher):
                failures += _publisher(built, work_dir)
        except Exception as error:
            failures.append(f"raised {type(error).__name__}: {error}")
    return [f"{component.kind} `{component.name}`: {f}" for f in failures]


def declaration_only(component: type[Component]) -> bool:
    """Whether the suite checks only a component's declaration.

    True for a loader or runtime with no entry in `offline`.

    Args:
        component: A component class.

    Returns:
        True when `check` can't exercise the component.
    """
    if issubclass(component, Loader):
        return component.name not in offline.LOADERS
    if issubclass(component, Runtime):
        return component.name not in offline.RUNTIMES
    return False


def _declaration(component: type[Component]) -> list[str]:
    """Check what every kind declares: docstring, options, dimensions, hint.

    Args:
        component: The component class.

    Returns:
        What failed.
    """
    failures = []
    if not (component.__doc__ or "").strip() or "__doc__" not in component.__dict__:
        failures.append("needs a docstring; it becomes its reference page")
    for name, field in component.Options.model_fields.items():
        if not field.description:
            failures.append(
                f"option `{name}` needs a description (Field(description=…))"
            )
    try:
        component.Options.model_validate(component.example_options)
    except ValidationError as error:
        failures.append(f"example_options do not validate: {error}")
    options = set(component.Options.model_fields)
    declared = {name: getattr(component, name) for name in component.declares}
    failures += _unknown_types(component, declared)
    taken = {
        d
        for d in (declared.get("takes", Value(None, "")).shape or ())
        if isinstance(d, str)
    }
    for dim in declared.get("gives", Value(None, "")).shape or ():
        if isinstance(dim, str) and dim not in options | taken:
            failures.append(
                f"`gives` has size `{dim}`, which is neither an option nor a size "
                "named in `takes`"
            )
    hint = component.hint(Problem("conformance", "a check failed", "something else"))
    if hint is not None and not isinstance(hint, str):
        failures.append("hint() must return a string or None")
    return failures


def _unknown_types(component: type[Component], declared: dict[str, Value]) -> list[str]:
    """Check every value type a component declares is one a module declares.

    Args:
        component: The component class.
        declared: Its declared values by attribute name, e.g. `takes`.

    Returns:
        What failed.
    """
    return [
        f"`{what}` is the value type `{value.type}`, which no module of "
        "model_service/value_types declares"
        for what, value in declared.items()
        if value.type is not None and value.type not in VALUE_TYPES
    ]


def _step(step: Step, work_dir: Path) -> list[str]:
    """Check a step keeps every item and gives its value as declared.

    Args:
        step: The step, built from its example options.
        work_dir: An empty directory for a fake slide.

    Returns:
        What failed.
    """
    takes = step.takes.resolve(step.options)
    if takes.type == "slide":
        return _slide_step(step, takes, work_dir)
    failures = []
    for n in (1, 3):
        values = fake_values(takes, n)
        out = np.asarray(run_component(step, values))
        if out.ndim == 0 or len(out) != n:
            got = 0 if out.ndim == 0 else len(out)
            failures.append(f"gave {got} values for {n}; a step keeps every item")
            continue
        taken = Value(None, str(values.dtype), tuple(values.shape[1:]))
        want = step.gives.resolve(step.options).given(takes, taken)
        failures += _value_matches(want, out, "gives")
    return failures


def _slide_step(step: Step, takes: Value, work_dir: Path) -> list[str]:
    """Check a step that takes the slide maps it to one item that fits what it gives.

    Args:
        step: The step, built from its example options.
        takes: What it takes, resolved.
        work_dir: An empty directory for a fake slide.

    Returns:
        What failed.
    """
    inputs = {"slide": fake_slide(work_dir / "slide.tiff")}
    with RunContext(work_dir / "run", inputs) as run:
        item = run.slide_item()
        contract = step.link(takes)
        out = step.map(item, run)
    failures = []
    if len(out) != 1 or out.keys != item.keys:
        failures.append(
            f"gave {len(out)} items with keys {out.keys}; a step keeps them"
        )
    taken = Value(takes.type, takes.dtype, (), takes.count)
    want = replace(contract.gives.given(contract.takes, taken), count="many")
    return failures + _value_matches(want, np.asarray(out.values), "gives")


def _sink(component: type[Component], work_dir: Path) -> list[str]:
    """Check a sink reads slide frame fields and writes a file with or without items.

    Args:
        component: The sink class.
        work_dir: An empty directory for its files.

    Returns:
        What failed with the first model output kind tried, or nothing.
    """
    assert issubclass(component, Sink)
    unknown = sorted(component.frame_reads - fake_frame().keys())
    if unknown:
        return [f"frame_reads {unknown} are not fields a slide source gives"]
    unknown = sorted(component.context_reads - {"tile_x", "tile_y"})
    if unknown:
        return [f"context_reads {unknown} are not fields a slide source gives"]
    # A sink may need one model output kind (an embedding table needs
    # embeddings), so it conforms if it works with either.
    first: list[str] = []
    for kind in ("scores", "embedding"):
        failures = _sink_with(component, work_dir / kind, fake_model({"type": kind}))
        if not failures:
            return []
        first = first or failures
    return first


def _sink_with(component: type[Sink], work_dir: Path, model: Any) -> list[str]:
    """Run a sink with no items and with some, and check it wrote an artifact.

    Args:
        component: The sink class.
        work_dir: A directory to create the runs' directories in.
        model: The fake model the run gets.

    Returns:
        What failed.
    """
    failures = []
    for label, batches in (("no items", []), ("two items", None)):
        directory = work_dir / label.replace(" ", "-")
        directory.mkdir(parents=True)
        try:
            path = run_component(component, batches, model=model, work_dir=directory)
        except Exception as error:
            failures.append(f"raised {type(error).__name__}: {error}")
            continue
        if not path.exists():
            failures.append(f"wrote no artifact for {label} ({path} is missing)")
    return failures


def _source(source: Source, work_dir: Path) -> list[str]:
    """Check a source gives its frame fields and loads its declared value and context.

    Args:
        source: The source, built from its example options.
        work_dir: An empty directory for its fake inputs.

    Returns:
        What failed.
    """
    result = run_component(source, work_dir=work_dir)
    failures = [
        f"the frame lacks the declared field `{name}`"
        for name in source.frame
        if name not in result.frame
    ]
    batch = result.batch
    if not isinstance(batch, Batch):
        return [*failures, f"load returned {type(batch).__name__}, not a Batch"]
    if len(batch) > len(result.keys):
        failures.append(f"loaded {len(batch)} items for {len(result.keys)} keys")
    failures += _value_matches(
        source.gives.resolve(source.options), batch.values, "gives"
    )
    for name, want in source.context.items():
        if name not in batch.context:
            failures.append(f"declares context `{name}` but the batch lacks it")
        else:
            failures += _value_matches(want, batch.context[name], f"context `{name}`")
    return failures


def _value_matches(declared: Value, values: np.ndarray, what: str) -> list[str]:
    """Check values fit their declaration.

    Args:
        declared: The declared value.
        values: One value per item, stacked.
        what: Which declaration, e.g. `gives`.

    Returns:
        What failed.
    """
    have = Value(None, str(values.dtype), tuple(values.shape[1:]))
    if not declared.fits(have):
        return [f"{what} is declared as {declared}, but the values are {have}"]
    if declared.type is None or declared.type not in VALUE_TYPES:
        return []
    check = VALUE_TYPES[declared.type].check
    return [f"{what}: {problem}" for item in values if (problem := check(item))][:1]


def _text(value: object) -> bool:
    """Whether a value is a non-empty string.

    Args:
        value: Anything.

    Returns:
        True for a non-empty string.
    """
    return isinstance(value, str) and bool(value)


def _loader(loader: Loader, work_dir: Path) -> list[str]:
    """Check a loader names its weights and fetches a local file.

    Args:
        loader: The loader, built from its example options.
        work_dir: An empty directory for the weights file.

    Returns:
        What failed.
    """
    failures = []
    if not _text(loader.revision()):
        failures.append("revision() must return a non-empty string naming the weights")
    weights = work_dir / "weights.bin"
    weights.write_bytes(b"tiny weights")
    local = type(loader).from_options(offline.LOADERS[loader.name](weights))
    assert isinstance(local, Loader)
    cache = work_dir / "cache"
    cache.mkdir()
    fetched = local.fetch(cache)
    if not isinstance(fetched, Path) or not fetched.exists():
        failures.append(f"fetch returned {fetched!r}, which does not exist")
    revision = local.revision()
    if not _text(revision):
        failures.append("revision() must return a non-empty string after fetch")
    expected = local.expected_revision()
    if expected is not None and expected != revision:
        failures.append(
            f"expected_revision() is {expected!r}, but revision() after fetch "
            f"is {revision!r}"
        )
    return failures


def _runtime(runtime: Runtime, work_dir: Path) -> list[str]:
    """Check a runtime loads tiny weights into a batch function.

    Args:
        runtime: The runtime, built from its example options.
        work_dir: An empty directory for the weights and its cache.

    Returns:
        What failed.
    """
    directory = work_dir / "weights"
    directory.mkdir()
    tiny = offline.RUNTIMES[runtime.name](directory)
    batch = tiny.batch
    run = runtime.load(
        tiny.weights,
        RuntimeContext(
            cache_dir=work_dir / "cache",
            takes=Value(None, str(batch.dtype), tuple(batch.shape[1:])),
            max_batch_size=len(batch),
        ),
    )
    if not callable(run):
        return [f"load returned {run!r}, not a function of a batch"]
    output = np.asarray(run(batch))
    failures = []
    if output.ndim == 0 or len(output) != len(batch):
        got = 0 if output.ndim == 0 else len(output)
        failures.append(
            f"the loaded function returned {got} rows for {len(batch)}; "
            "it maps each tile of a batch to one output"
        )
    providers = runtime.active_providers()
    if not isinstance(providers, list) or not all(_text(p) for p in providers):
        failures.append(f"active_providers() returned {providers!r}, not names")
    return failures


def _converter(converter: InputConverter, work_dir: Path) -> list[str]:
    """Check a converter's EAD entry and its input from a fake job.

    Args:
        converter: The converter, built from its example options.
        work_dir: An empty directory for the fake job and the input.

    Returns:
        What failed.
    """
    item = EmpaiaInput(
        "input",
        slide="slide",
        parameter={"type": "number", "description": "A parameter."},
    )
    failures = []
    fragment = converter.io_fragment(item)
    if not isinstance(fragment, dict) or not _text(fragment.get("type")):
        failures.append(
            f"io_fragment needs a string `type`, e.g. {{'type': 'wsi'}}; got {fragment!r}"
        )
    gateway = FakeGateway(work_dir, input_types={item.name: converter.ead_type})
    directory = work_dir / "input"
    directory.mkdir()
    value = asyncio.run(converter.materialize(gateway, item, directory))
    if converter.gives_file:
        if (
            not isinstance(value, Path)
            or value.parent != directory
            or not value.exists()
        ):
            failures.append(
                f"materialize returned {value!r}; with gives_file it writes a "
                "file in the directory it is given"
            )
    else:
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            failures.append(
                f"materialize returned {value!r}; without gives_file it gives "
                "a JSON value"
            )
    if gateway.writes:
        failures.append("materialize wrote to EMPAIA; a converter only reads")
    return failures


def _publisher(publisher: Publisher, work_dir: Path) -> list[str]:
    """Check a publisher's EAD entry and its prepare-then-commit on a fake job.

    Args:
        publisher: The publisher, built from its example options.
        work_dir: An empty directory for the fake job and the sample file.

    Returns:
        What failed.
    """
    item = EmpaiaOutput("output", slide="slide")
    failures = []
    fragment = publisher.io_fragment(item)
    if not isinstance(fragment, dict) or fragment.get("type") not in publisher.emits:
        failures.append(
            f"io_fragment's `type` must be one it emits ({sorted(publisher.emits)}); "
            f"got {fragment!r}"
        )
    sample = sample_artifact(publisher.reads_format, work_dir)
    if sample is None:
        return [
            *failures,
            f"tests.components.helpers.empaia.SAMPLES has no `{publisher.reads_format}` "
            "file to publish; add a writer for the format",
        ]
    artifact, media_type = sample
    gateway = FakeGateway(work_dir)

    async def publish() -> list[tuple[str, str]]:
        """Prepare the publication, note the writes so far, then commit.

        Returns:
            The writes `prepare` made.
        """
        commit = await publisher.prepare(gateway, item, artifact, media_type)
        prepared = list(gateway.writes)
        await commit()
        return prepared

    prepared = asyncio.run(publish())
    if prepared:
        calls = ", ".join(call for call, _ in prepared)
        failures.append(f"prepare wrote to EMPAIA ({calls}); only its commit may")
    if len(gateway.writes) == len(prepared):
        failures.append("commit wrote nothing to EMPAIA")
    return failures
