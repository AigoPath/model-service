"""Output: writes the pipeline's final value into one file of its value type's format."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from components._kinds.chained import OUTPUTS, Chained


if TYPE_CHECKING:
    from pathlib import Path

    from components._kinds.chained import ChainVisitor
    from components._kinds.items import Grid, Items
    from components._kinds.run_context import RunContext
    from components._kinds.values import Value


@dataclass(frozen=True)
class Destination:
    """Where an output writes.

    Attributes:
        name: The output's name in the pipeline file.
        directory: The directory its artifact goes in; the runner moves the
            artifact to its destination only when the whole run succeeded.
    """

    name: str
    directory: Path

    def path(self, extension: str) -> Path:
        """The artifact's path.

        Args:
            extension: The format's file extension, without the dot.

        Returns:
            `<directory>/<name>.<extension>`.
        """
        return self.directory / f"{self.name}.{extension}"


class Output(Chained):
    """Writes the final value into a file of the format its value type has.

    The runner calls `open` once, `add` for each batch (once for a value of
    one item), then `close`. Which counts it accepts is the count of `takes`.

    Attributes:
        takes: The value it takes, the one the last step gives.
        gives: The value it writes, e.g. `region_values`; a type left out
            means the type it took.
        ordered: True if items must arrive in key order.
    """

    kind: ClassVar[str] = "output"
    folder: ClassVar[str] = "outputs"
    ordered: ClassVar[bool] = False

    def accept(self, visitor: ChainVisitor) -> None:
        """Hand this output to the visitor.

        Args:
            visitor: What walks the chain.
        """
        visitor.output(self)

    @abstractmethod
    def open(
        self, destination: Destination, value: Value, run: RunContext, grid: Grid | None
    ) -> None:
        """Start collecting; called once, before any batch.

        Args:
            destination: Where to write.
            value: The value it takes with every size the catalog knows.
            run: The run's artifacts, e.g. the regions or the tissue mask.
            grid: How the last split cut the slide, for a value of many
                items; None for a value of one item.
        """

    @abstractmethod
    def add(self, items: Items) -> None:
        """Collect one batch.

        Args:
            items: The items' data, placements and metadata.
        """

    @abstractmethod
    def close(self) -> Path:
        """Finish the artifact; called once, even when no batch came.

        Returns:
            The path of the written artifact.
        """

    def abort(self) -> None:
        """Release what was collected; called instead of `close` when the run fails.

        The runner removes the destination's directory afterwards, so only
        resources held elsewhere (temporary files, memory maps) need releasing.
        """


Output.slots = (OUTPUTS,)
