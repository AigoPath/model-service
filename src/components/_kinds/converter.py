"""Input converter: turns one EMPAIA input type into a typed run input."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from components._kinds.component import Component
from components._kinds.slot import Slot


if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue

    from components._kinds.empaia import EmpaiaJobGateway


@dataclass(frozen=True)
class EmpaiaInput:
    """One input of an EMPAIA app, as a converter sees it.

    Attributes:
        name: The EAD io key, the pipeline's input or parameter name.
        slide: The io key of the app's `wsi` input, which other entries
            reference; None if the app has none.
        parameter: For a standalone parameter, the JSON Schema of the parameter
            (its `type` and `description`).
    """

    name: str
    slide: str | None = None
    parameter: dict[str, Any] = field(default_factory=dict)


class InputConverter(Component):
    """Converts one EMPAIA input type (`wsi`, `rectangle`, ...) into a run input.

    The pipeline's `providers.empaia` declares each input's type, and that type
    picks the converter, so nothing is guessed from the data. A converter
    contributes the input's EAD io entry and materialises it for a run: a
    file in the attempt's workspace, or a value read at admission.

    Attributes:
        ead_type: The EAD input type it converts.
        gives_file: True if `materialize` writes a file the pipeline reads;
            False if it gives a value, read when the job is admitted.
    """

    kind: ClassVar[str] = "converter"
    folder: ClassVar[str] = "providers/empaia/converters"
    ead_type: ClassVar[str]
    gives_file: ClassVar[bool] = True

    @classmethod
    def example(cls) -> dict[str, Any]:
        """The converter as `providers.empaia` names it, by its input's `type:`.

        Returns:
            The `inputs:` block of one input.
        """
        return {"inputs": {"<name>": {"type": cls.ead_type, **cls.example_options}}}

    def facts(self) -> list[tuple[str, str]]:
        """The EAD input type and whether it gives a file.

        Returns:
            Label and Markdown value.
        """
        return [
            ("EAD input type", f"`{self.ead_type}`"),
            ("Gives", "a file" if self.gives_file else "a value"),
        ]

    @abstractmethod
    def io_fragment(self, item: EmpaiaInput) -> dict[str, Any]:
        """The EAD `io` entry of the input.

        Args:
            item: The input.

        Returns:
            The entry, e.g. `{"type": "wsi"}`.
        """

    @abstractmethod
    async def materialize(
        self, gateway: EmpaiaJobGateway, item: EmpaiaInput, directory: Path
    ) -> Path | JsonValue:
        """Fetch the job's input through the gateway's input reads.

        Args:
            gateway: The job's gateway.
            item: The input.
            directory: An empty directory of its own for a file.

        Returns:
            The file in `directory`, or the value.

        Raises:
            EmpaiaGatewayError: With a safe message, if the input cannot be read.
        """


EMPAIA_INPUTS: Slot[InputConverter] = Slot(
    "EMPAIA provider settings", "inputs", InputConverter
)
InputConverter.slots = (EMPAIA_INPUTS,)
