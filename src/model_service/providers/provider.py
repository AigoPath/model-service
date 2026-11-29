"""The provider contract: what a provider is and every method it writes.

A provider is a `Provider` (here) listed in `providers/registry.py`. The control plane
process and the pipeline runner compose the providers there and name none
of them. A provider writes:

- `Provider.control_plane` and `Provider.input_access`: what it adds to each process;
- a `ProviderAdapter` (contracts/provider.py): `identify`, `prepare` and
  `finish`, admitting a job and finishing it, with the types they take and
  return in contracts/scheduling.py;
- an `InputAccessFactory` (contracts/input_access.py) whose `create` returns an
  `InputAccess`: `input_path`, `output_path`, `aclose`.

Each provider imports what only one process needs inside the method for it:
the pipeline runner loads provider modules, so those import no api/ code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Mapping

    from fastapi import APIRouter

    from model_service.catalog import Catalog
    from model_service.contracts.input_access import InputAccessFactory
    from model_service.contracts.invocation import InputAccessKind
    from model_service.contracts.provider import ProviderAdapter
    from model_service.contracts.scheduling import Scheduler
    from model_service.control_plane.scheduler.settings import SchedulerSettings
    from model_service.pipeline_runner.settings import ReplicaSettings


type RouteFactory = Callable[[Scheduler], APIRouter]


@dataclass(frozen=True, slots=True)
class ControlPlaneContribution:
    """What a provider adds to the control plane.

    Attributes:
        adapter: Its scheduler adapter.
        routes: Its routes, if any.
        background: Work that runs while the control plane serves, cancelled when it
            stops.
    """

    adapter: ProviderAdapter
    routes: RouteFactory | None = None
    # Runs while the control plane serves and is cancelled when it stops.
    background: Callable[[], Coroutine[None, None, None]] | None = None


class Provider(ABC):
    """A source of jobs: how they are admitted, read and finished."""

    @abstractmethod
    def control_plane(
        self, catalog: Callable[[], Catalog], settings: SchedulerSettings
    ) -> ControlPlaneContribution:
        """Build what this provider adds to the control plane.

        Args:
            catalog: Gives the deployed models and pipelines in use.
            settings: the control plane's scheduler settings.

        Returns:
            The provider's scheduler adapter, and its routes and background work if any.
        """
        ...

    @abstractmethod
    def input_access(
        self, settings: ReplicaSettings
    ) -> Mapping[InputAccessKind, InputAccessFactory]:
        """Build the adapters the pipeline runner uses for the inputs this provider hands out.

        Args:
            settings: The runner replica's settings.

        Returns:
            The access adapters by the input access kind they serve.
        """
        ...
