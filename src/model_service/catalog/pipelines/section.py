"""A section of a pipeline's `providers:`: how a provider offers the pipeline.

Each provider that offers pipelines beyond the public API owns one key of
`providers:`, e.g. `empaia`, and gives the catalog a `PipelineSection` for it:
its schema, and how its value resolves once the pipeline has. The resolved
value is the pipeline's offer, read with `pipeline.offer(section)`. The
catalog knows no provider; the composition root (model_service/composition/)
passes the sections to the loader, and a key no section owns is an error.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from pydantic import ConfigDict, Field, create_model


if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic import BaseModel

    from model_service.catalog.context import ResolveContext
    from model_service.catalog.pipelines.declaration import Pipeline
    from model_service.registry import Registry


PATH = ("providers",)
_CONFIG = ConfigDict(frozen=True, extra="forbid")
_DOC = "How the pipeline is offered beyond the public API."


class PipelineSection[T](ABC):
    """One key of `providers:`, and what its value resolves to.

    Attributes:
        key: The key under `providers:`, e.g. `empaia`.
        description: What the key holds, for the schema.
    """

    key: str
    description: str

    @abstractmethod
    def schema(self, registry: Registry) -> type[BaseModel]:
        """The model of the key's value, for the file schema.

        Args:
            registry: The components files may name.

        Returns:
            The model.
        """
        ...

    @abstractmethod
    def resolve(self, ctx: ResolveContext, raw: object, pipeline: Pipeline) -> T | None:
        """Resolve the key's value and run the provider's checks.

        Args:
            ctx: Resolves components and collects errors, at
                `providers.<key>`.
            raw: The value as the file wrote it, not None.
            pipeline: The pipeline, resolved without its offers.

        Returns:
            The offer, or None after recording what's wrong.
        """
        ...


def providers_schema(
    registry: Registry, sections: Sequence[PipelineSection[Any]]
) -> type[BaseModel]:
    """`providers:` for the file schema: one key per section.

    Args:
        registry: The components files may name.
        sections: The sections there are.

    Returns:
        The model of `providers:`.
    """
    return create_model(  # type: ignore[call-overload]
        "Providers",
        __config__=_CONFIG,
        __doc__=_DOC,
        **{
            s.key: (s.schema(registry) | None, Field(None, description=s.description))
            for s in sections
        },
    )


def resolve_offers(
    ctx: ResolveContext, raw: object, pipeline: Pipeline
) -> dict[str, object]:
    """Resolve each section's key of `providers:`.

    Args:
        ctx: Collects errors and holds the sections.
        raw: The `providers:` value; None when the pipeline has none.
        pipeline: The pipeline, resolved without its offers.

    Returns:
        The offers by key; those that failed are left out, their errors
        recorded.
    """
    if raw is None:
        return {}
    keys = create_model(  # type: ignore[call-overload]
        "Providers",
        __config__=_CONFIG,
        __doc__=_DOC,
        **{s.key: (Any, Field(None, description=s.description)) for s in ctx.sections},
    )
    fields = ctx.fields(keys, raw, PATH)
    if fields is None:
        return {}
    values = dict(fields)
    offers: dict[str, object] = {}
    for section in ctx.sections:
        value = values[section.key]
        if (
            value is not None
            and (offer := section.resolve(ctx, value, pipeline)) is not None
        ):
            offers[section.key] = offer
    return offers
