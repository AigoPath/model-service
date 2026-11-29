"""The `my_component` step: <what it does to each item>.

Copy to `src/components/steps/<name>.py` and replace
`my_component`, `MyComponent` and the placeholders in <angle brackets>.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import Field

from components import Options, Step, Value


if TYPE_CHECKING:
    import numpy as np


class MyComponentOptions(Options):
    """Options of the `my_component` step.

    Attributes:
        factor: <What the option changes>.
    """

    factor: float = Field(1.0, gt=0, description="<What the option changes>.")


class MyComponent(Step):
    """<One sentence: what it does and where to use it>.

    `post: [{use: my_component}]` in a model, or a step of a pipeline.
    """

    name = "my_component"
    Options = MyComponentOptions
    example_options: ClassVar[dict[str, Any]] = {"factor": 1.0}
    # Any type and shape in, the same out; a name such as "dim" in both keeps that
    # size, and a `None` type in `gives` keeps the type taken.
    takes: ClassVar[Value] = Value(type=None, dtype="float32", shape=None)
    gives: ClassVar[Value] = Value(type=None, dtype="float32", shape=None)
    options: MyComponentOptions

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Transform each item's value; keep every item, in order.

        Args:
            values: One value per item, as declared in `takes`.

        Returns:
            One value per item, as declared in `gives`.
        """
        return values * self.options.factor
