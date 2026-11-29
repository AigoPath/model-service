"""A pipeline's `output:`: the name its final value is written under.

```yaml
steps:
  - {use: tiles}
  - {model: prostate-classifier-1}
  - {use: stitch}
output: heatmap
```

The value the last step gives is the pipeline's output: one item whose value
type has a data format, e.g. the map a `stitch` makes or the table a `stack`
makes. It is written in that format. The name is a fixed key of the file: it
names the artifact and is what callers and providers refer to, so it cannot be
set from a parameter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from model_service.value_types import ValueTypeError, get


if TYPE_CHECKING:
    from components import Value
    from model_service.catalog import chain
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.errors import YamlPath
    from model_service.formats.media_type import Format
    from model_service.value_types import ValueType


NAME = re.compile(r"[a-z][a-z0-9]*(_[a-z0-9]+)*")
PATH: YamlPath = ("output",)


@dataclass(frozen=True)
class PipelineOutput:
    """The pipeline's output, checked against the final value.

    Attributes:
        name: The output's name, also its artifact's name.
        value: The final value, one item, with every size the catalog knows.
    """

    name: str
    value: Value

    @property
    def value_type(self) -> ValueType:
        """The value type of the final value."""
        return get(self.value.type or "")

    @property
    def format(self) -> Format:
        """The data format of the file it is written in."""
        return self.value_type.file_format()


def check(ctx: ResolveContext, name: str, end: chain.End) -> PipelineOutput | None:
    """Check the final value can be written as a file.

    Args:
        ctx: Collects errors.
        name: The output's name, already validated.
        end: The final value and who gives it.

    Returns:
        The output, or None after an error.
    """
    value = end.value
    if value.count != "one":
        why = "many items, and a file holds one"
    elif not _has_format(value):
        why = f"and the value type `{value.type}` has no data format"
    else:
        return PipelineOutput(name, value)
    ctx.error(
        PATH,
        f"`output: {name}` cannot be written: {end.giver} gives {value}, {why}",
        "The last step gives one item whose value type has a data format, "
        "e.g. the map of a `stitch` or the table of a `stack`",
        "end the steps with a gather such as `stitch` or `stack`",
    )
    return None


def _has_format(value: Value) -> bool:
    """Whether a value's type is written in a data format.

    Args:
        value: The final value.

    Returns:
        True if its type names a format.
    """
    try:
        get(value.type or "").file_format()
    except ValueTypeError:
        return False
    return True
