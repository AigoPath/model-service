"""Validate the AppService response fields consumed by the gateway.

Unknown fields are ignored, but required fields, numeric bounds, and finite values are
checked before data reaches input preparation or image publication.
"""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from components import EmpaiaGatewayError
from model_service.providers.empaia.app_service.gateway import JobMode


type FiniteNumber = Annotated[float, Field(allow_inf_nan=False)]
type PositiveNumber = Annotated[FiniteNumber, Field(gt=0)]


class EmpaiaResponse(BaseModel):
    """Provide strict response validation and translation to a safe nonretryable gateway error."""

    model_config = ConfigDict(strict=True, extra="ignore", allow_inf_nan=False)

    @classmethod
    def parse(cls, value: object) -> Self:
        """Validate decoded provider data without exposing raw response content in errors.

        Args:
            value: The decoded JSON response.

        Returns:
            The validated response.

        Raises:
            EmpaiaGatewayError: Not retryable if the data fails validation.
        """
        try:
            return cls.model_validate(value)
        except ValidationError as error:
            raise EmpaiaGatewayError(
                "EMPAIA AppService returned an invalid response", retryable=False
            ) from error


class ConfigurationResponse(EmpaiaResponse):
    """Represent global and customer configuration sections returned by AppService."""

    global_values: dict[str, JsonValue] = Field(default_factory=dict, alias="global")
    customer_values: dict[str, JsonValue] = Field(
        default_factory=dict, alias="customer"
    )

    def merged(self) -> dict[str, JsonValue]:
        """Combine configuration sections only when their keys are disjoint, rejecting ambiguous values.

        Returns:
            The global and customer values in one mapping.

        Raises:
            EmpaiaGatewayError: Not retryable if both sections set a key.
        """
        if self.global_values.keys() & self.customer_values.keys():
            raise EmpaiaGatewayError(
                "EMPAIA configuration contains ambiguous values", retryable=False
            )
        return self.global_values | self.customer_values


class ModeResponse(EmpaiaResponse):
    """The App Service's answer to how the job was started.

    Attributes:
        mode: The job's mode.
    """

    mode: Annotated[JobMode, Field(strict=False)]


class DirectAccessResponse(EmpaiaResponse):
    """The RationAI direct-access route's answer: where the slide's file is stored.

    Attributes:
        physical_path: The file's absolute path under the CDS data directory.
        storage_path: Its path relative to that directory.
        direct_access_supported: Whether the file may be read in place.
    """

    physical_path: str | None = None
    storage_path: str | None = None
    direct_access_supported: bool = False

    @property
    def path(self) -> str | None:
        """The absolute path if CDS gave one, else the relative one."""
        return self.physical_path or self.storage_path
