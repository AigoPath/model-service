"""`wsi`: the job's slide, linked from the installation's slide volume."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from components import EmpaiaGatewayError, EmpaiaInput, InputConverter


if TYPE_CHECKING:
    from pathlib import Path

    from components import DirectAccess, EmpaiaJobGateway


class Wsi(InputConverter):
    """A slide input: the file it is stored as, linked under its own name.

    The RationAI direct-access route names the file on the slide volume,
    which model-service mounts where the installation's CDS does. A MIRAX
    `.mrxs` comes with its data directory. A slide the route has no path for
    is refused: model-service does not download slides.
    """

    name = "wsi"
    ead_type = "wsi"

    def io_fragment(self, item: EmpaiaInput) -> dict[str, Any]:
        """Declare a slide.

        Args:
            item: The input.

        Returns:
            `{"type": "wsi"}`.
        """
        return {"type": "wsi"}

    async def materialize(
        self, gateway: EmpaiaJobGateway, item: EmpaiaInput, directory: Path
    ) -> Path:
        """Link the slide's file into `directory`.

        Args:
            gateway: The job's gateway.
            item: The input.
            directory: Where to link it.

        Returns:
            The link.

        Raises:
            EmpaiaGatewayError: Not retryable if the slide is not on the slide
                volume or does not support direct access; retryable if the
                file is missing or linking fails.
        """
        direct = await gateway.direct_access(item.name)
        if direct is None:
            raise EmpaiaGatewayError.invalid(
                "EMPAIA slide is not on the slide volume model-service reads"
            )
        return link_direct_input(direct, directory)


def link_direct_input(direct: DirectAccess, directory: Path) -> Path:
    """Link the shared file into `directory` under its own name and return the link.

    The name is kept because slide readers pick the format by extension, and a
    MIRAX `.mrxs` file is linked together with its same-named data directory.

    Args:
        direct: The shared file and whether direct access is supported.
        directory: The existing directory to link into.

    Returns:
        The link to the file.

    Raises:
        EmpaiaGatewayError: Not retryable if the input does not support direct
            access; retryable if the file is missing or linking fails.
    """
    if not direct.supported:
        raise EmpaiaGatewayError.invalid("EMPAIA input does not support direct access")
    source = direct.storage_path
    try:
        if not source.is_file():
            raise EmpaiaGatewayError(
                "EMPAIA input is unavailable on shared storage", retryable=True
            )
        link = directory / source.name
        link.symlink_to(source)
        companion = source.with_suffix("")
        if source.suffix.lower() == ".mrxs" and companion.is_dir():
            (directory / companion.name).symlink_to(companion, target_is_directory=True)
        return link
    except OSError as error:
        raise EmpaiaGatewayError(
            "EMPAIA input could not be linked from shared storage", retryable=True
        ) from error
