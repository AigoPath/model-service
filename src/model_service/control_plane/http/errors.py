"""The public control plane's error envelope: `{code, message, retryable}`, and how errors map to it."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import http_exception_handler

from model_service.contracts.failures import UnknownModelError
from model_service.control_plane.scheduler.public import (
    SchedulingUnavailableError,
    UnknownExecutionError,
)


if TYPE_CHECKING:
    from starlette.responses import Response


class ApiErrorCode(StrEnum):
    """Error codes the control plane answers with."""

    INVALID_REQUEST = "invalid_request"
    UNKNOWN_MODEL = "unknown_model"
    UNKNOWN_PIPELINE = "unknown_pipeline"
    SCHEDULE_CONFLICT = "schedule_conflict"
    SCHEDULING_UNAVAILABLE = "scheduling_unavailable"
    UNKNOWN_EXECUTION = "unknown_execution"
    RUNNER_BACKPRESSURE = "pipeline_runner_backpressure"
    RUNNER_UNAVAILABLE = "pipeline_runner_unavailable"
    UNAUTHENTICATED = "unauthenticated"
    FORBIDDEN = "forbidden"


@dataclass(frozen=True, slots=True)
class ErrorDetail:
    """An API error.

    Attributes:
        code: Machine-readable error code.
        message: Message safe to show callers.
        retryable: Whether the same request may succeed later.
    """

    code: str
    message: str
    retryable: bool


@dataclass(frozen=True, slots=True)
class ErrorResponse:
    """The control plane's error body.

    Attributes:
        detail: The error.
    """

    detail: ErrorDetail


ERRORS: dict[int | str, dict[str, Any]] = {
    code: {"model": ErrorResponse} for code in (404, 409, 422, 429, 503)
}


def unavailable(error: Exception) -> HTTPException:
    """Map a storage outage to a retryable 503.

    Args:
        error: The scheduling outage, whose message is safe to show.

    Returns:
        The HTTP error to raise.
    """
    return http_error(
        503, ApiErrorCode.SCHEDULING_UNAVAILABLE, str(error), retryable=True
    )


def install_error_handlers(app: FastAPI) -> None:
    """Answer the scheduler's errors in the envelope wherever a route raises them.

    A storage outage is a retryable 503 and an unknown execution a 404, so
    routes call the scheduler without translating either.

    Args:
        app: The application whose routes call the scheduler.
    """

    async def scheduling_unavailable(request: Request, error: Exception) -> Response:
        """Answer a storage outage.

        Args:
            request: The request.
            error: The `SchedulingUnavailableError`.

        Returns:
            The 503 response.
        """
        return await http_exception_handler(request, unavailable(error))

    async def unknown_execution(request: Request, _error: Exception) -> Response:
        """Answer a request for an execution that does not exist.

        Args:
            request: The request.
            _error: The `UnknownExecutionError`.

        Returns:
            The 404 response.
        """
        return await http_exception_handler(
            request,
            http_error(404, ApiErrorCode.UNKNOWN_EXECUTION, "execution does not exist"),
        )

    app.add_exception_handler(SchedulingUnavailableError, scheduling_unavailable)
    app.add_exception_handler(UnknownExecutionError, unknown_execution)


def lookup_error(error: Exception) -> HTTPException:
    """Map a model or pipeline lookup failure to a 404.

    Args:
        error: An `UnknownModelError` or `UnknownPipelineError`.

    Returns:
        404 naming what is not deployed.
    """
    if isinstance(error, UnknownModelError):
        return http_error(404, ApiErrorCode.UNKNOWN_MODEL, "model is not deployed")
    return http_error(404, ApiErrorCode.UNKNOWN_PIPELINE, "pipeline is not deployed")


def http_error(
    status_code: int,
    code: str,
    message: str,
    *,
    retryable: bool = False,
    headers: dict[str, str] | None = None,
) -> HTTPException:
    """Build an HTTP error with the control plane's `{code, message, retryable}` detail.

    Args:
        status_code: The HTTP status.
        code: The API error code.
        message: A message safe to show the caller.
        retryable: Whether the caller may retry the same request.
        headers: Extra response headers.

    Returns:
        The exception to raise.
    """
    return HTTPException(
        status_code=status_code,
        detail={"code": code, "message": message, "retryable": retryable},
        headers=headers,
    )
