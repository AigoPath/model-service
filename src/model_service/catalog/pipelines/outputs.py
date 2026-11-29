"""A pipeline's `outputs:`: each name an output component writes from the final value.

```yaml
outputs:
  heatmap: {use: stitch}
  purity: {use: region_fraction, threshold: {parameter: threshold}}
```

All outputs take the value the last step gives and write it in the data format
of the value type they make. An output's name is a fixed key of the file: it
names the file and is what callers and providers refer to, so it cannot be set
from a parameter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from components import slots
from model_service.catalog import chain
from model_service.value_types import ValueTypeError, get


if TYPE_CHECKING:
    from collections.abc import Callable

    from components import Chained, Value
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.errors import YamlPath
    from model_service.catalog.pipelines.steps import PlanTarget
    from model_service.formats.media_type import Format


NAME = re.compile(r"[a-z][a-z0-9]*(_[a-z0-9]+)*")
PATH: YamlPath = ("outputs",)


@dataclass(frozen=True)
class PipelineOutput:
    """One entry of `outputs:`, checked against the final value.

    Attributes:
        name: The output's name, also its file's name.
        component: The output component, or a gather written in its type's format.
        takes: The final value it takes, with every size the catalog knows.
        writes: The value it writes; its type picks the file format.
    """

    name: str
    component: Chained
    takes: Value
    writes: Value

    @property
    def format(self) -> Format:
        """The data format of the file it writes.

        Raises:
            ValueTypeError: If the written type has no file format; loading
                refuses such an output.
        """
        return get(self.writes.type or "").file_format()

    def spelled_out(self) -> dict[str, Any]:
        """`use` and every option.

        Returns:
            The component as a catalog value.
        """
        return self.component.spelled_out()

    def tuned(self, tune: Callable[[Chained], Chained]) -> PipelineOutput:
        """The output with its component rebuilt for new options.

        Args:
            tune: Rebuilds a component.

        Returns:
            The tuned output.
        """
        return PipelineOutput(self.name, tune(self.component), self.takes, self.writes)

    def apply(self, target: PlanTarget) -> None:
        """Add the output to a plan, as a fresh instance the run owns.

        Args:
            target: The plan builder.
        """
        target.output(self.name, self.component.fresh())


def outputs(ctx: ResolveContext, value: object) -> dict[str, Chained] | None:
    """Resolve `outputs:` into components by name.

    Args:
        ctx: Collects errors and resolves components.
        value: The `outputs:` value.

    Returns:
        The output components by name, or None if the block is wrong or any failed.
    """
    if not isinstance(value, dict) or not value:
        ctx.error(
            PATH,
            "missing `outputs:`" if not value else "not a mapping",
            "`outputs: {<name>: {use: <output>, …}, …}`",
            "add at least one output under `outputs:`",
        )
        return None
    found = {name: _output(ctx, name, entry) for name, entry in value.items()}
    resolved = {name: c for name, c in found.items() if c is not None}
    return resolved if len(resolved) == len(found) else None


def _output(ctx: ResolveContext, name: object, entry: object) -> Chained | None:
    """Resolve one named output.

    Args:
        ctx: Collects errors and resolves components.
        name: The key the file wrote.
        entry: The output as the file wrote it.

    Returns:
        The component, or None after an error.
    """
    path: YamlPath = (*PATH, str(name))
    if not isinstance(name, str) or not NAME.fullmatch(name):
        ctx.error(
            path,
            f"`{name}` is not a snake_case name",
            "Names like `heatmap` or `tumor_purity`; the file is named after it",
            "rename the output",
        )
        return None
    if isinstance(entry, dict) and "use" not in entry and "parameter" in entry:
        ctx.error(
            path,
            "an output cannot be bound to a parameter",
            "`outputs: {<name>: {use: <output>, …}}`; the name is fixed",
            "write the output component; bind its options instead",
        )
        return None
    return ctx.component(slots.OUTPUTS, entry, path)


def check(
    ctx: ResolveContext, components: dict[str, Chained], end: chain.End
) -> tuple[PipelineOutput, ...] | None:
    """Check every output takes the final value and writes a file format.

    Args:
        ctx: Collects errors.
        components: The output components by name.
        end: The final value and who gives it.

    Returns:
        The checked outputs in file order, or None after an error.
    """
    found: list[PipelineOutput] = []
    ok = True
    for name, component in components.items():
        path: YamlPath = (*PATH, name)
        contract = component.link(end.value)
        link = chain.Link(
            path,
            f"`{component.name}`",
            contract.takes,
            contract.gives,
            component,
            contract.refusal,
        )
        if not chain.takes(ctx, link, end):
            ok = False
            continue
        writes = contract.gives.given(contract.takes, end.value)
        if not _has_format(writes):
            ctx.error(
                path,
                f"`{component.name}` writes {writes}, a value type with no file format",
                "An output writes a value type that has a data format",
                "end the steps with a gather, or use an output that makes a "
                "value of a type with a format",
            )
            ok = False
            continue
        found.append(PipelineOutput(name, component, contract.takes, writes))
    return tuple(found) if ok else None


def _has_format(value: Value) -> bool:
    """Whether a value's type is written in a data format.

    Args:
        value: The value an output writes.

    Returns:
        True if its type names a format.
    """
    try:
        get(value.type or "").file_format()
    except ValueTypeError:
        return False
    return True
