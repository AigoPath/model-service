"""EMPAIA annotations a user drew, as regions in the `regions` format.

Rectangles, polygons and circles are read with the App Service's field
names, in slide level-0 pixels; shapely builds the geometry, and a circle
becomes a polygon of 64 sides. Each region keeps its annotation's ID; data
without one (a test double) is named after the input.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from components import EmpaiaGatewayError
from components.value_types import regions as regions_format


if TYPE_CHECKING:
    from pathlib import Path

    from shapely.geometry.base import BaseGeometry

    from components import EmpaiaJobGateway
    from components.value_types.regions import Region


REGIONS_FILE = "regions.geojson"

type FiniteNumber = Annotated[float, Field(allow_inf_nan=False)]
type PositiveNumber = Annotated[FiniteNumber, Field(gt=0)]
type Point = Annotated[list[FiniteNumber], Field(min_length=2, max_length=2)]


class _Annotation(BaseModel):
    """An annotation's ID, when the App Service gives one."""

    model_config = ConfigDict(strict=True, extra="ignore", allow_inf_nan=False)

    id: str | None = None

    @classmethod
    def parse(cls, value: object) -> Self:
        """Validate the annotation without exposing its content in errors.

        Args:
            value: The annotation, as the App Service answers it.

        Returns:
            The validated annotation.

        Raises:
            EmpaiaGatewayError: Not retryable if the data fails validation.
        """
        try:
            return cls.model_validate(value)
        except ValidationError as error:
            raise EmpaiaGatewayError.invalid(
                "EMPAIA AppService returned an invalid response"
            ) from error


class _Rectangle(_Annotation):
    """A rectangle from its upper-left corner and size."""

    upper_left: Point
    width: PositiveNumber
    height: PositiveNumber

    def geometry(self) -> BaseGeometry:
        """The rectangle as a polygon.

        Returns:
            A polygon in level-0 pixels.
        """
        from shapely import box

        x, y = self.upper_left
        return box(x, y, x + self.width, y + self.height)


class _Polygon(_Annotation):
    """A polygon from its corners."""

    coordinates: Annotated[list[Point], Field(min_length=3)]

    def geometry(self) -> BaseGeometry:
        """The polygon, made valid if it crosses itself.

        Returns:
            A polygon or multipolygon in level-0 pixels.
        """
        from shapely import Polygon, make_valid

        return make_valid(Polygon(self.coordinates))


class _Circle(_Annotation):
    """A circle from its centre and radius."""

    center: Point
    radius: PositiveNumber

    def geometry(self) -> BaseGeometry:
        """The circle as a 64-sided polygon.

        Returns:
            A polygon in level-0 pixels.
        """
        from shapely import Point as ShapelyPoint

        return ShapelyPoint(self.center).buffer(self.radius, quad_segs=16)


_MODELS: dict[str, type[_Rectangle | _Polygon | _Circle]] = {
    "rectangle": _Rectangle,
    "polygon": _Polygon,
    "circle": _Circle,
}


def region(value: object, ead_type: str, fallback_id: str) -> Region:
    """Read one drawn annotation as a region.

    Args:
        value: The annotation, as the App Service answers it.
        ead_type: `rectangle`, `polygon` or `circle`.
        fallback_id: The region's ID if the data has none.

    Returns:
        The region, in level-0 pixels.

    Raises:
        EmpaiaGatewayError: Not retryable if the data is not that annotation
            or encloses no area.
    """
    parsed = _MODELS[ead_type].parse(value)
    shape = parsed.geometry()
    if shape.is_empty or shape.area <= 0:
        raise EmpaiaGatewayError.invalid(f"EMPAIA {ead_type} input encloses no area")
    return regions_format.Region(parsed.id or fallback_id, shape)


def collection_regions(value: object, item_type: str, name: str) -> tuple[Region, ...]:
    """Read a collection of drawn annotations as regions.

    Args:
        value: The collection, as the App Service answers it, with its `items`.
        item_type: The items' EAD type.
        name: The input's name, for the IDs of items without one.

    Returns:
        One region per item, in the collection's order.

    Raises:
        EmpaiaGatewayError: Not retryable if the data is not such a collection.
    """
    items = value.get("items") if isinstance(value, dict) else None
    if not isinstance(items, list):
        raise EmpaiaGatewayError.invalid(
            "EMPAIA AppService returned an invalid response"
        )
    return tuple(
        region(item, item_type, f"{name}-{index}") for index, item in enumerate(items)
    )


def write_regions(destination: Path, regions: tuple[Region, ...]) -> None:
    """Write regions in the `regions` format.

    Args:
        destination: The file to write, in a directory that exists.
        regions: The regions.

    Raises:
        EmpaiaGatewayError: Retryable if the file cannot be written.
    """
    try:
        regions_format.write(destination, regions)
    except OSError as error:
        raise EmpaiaGatewayError(
            "EMPAIA region input could not be materialized", retryable=True
        ) from error


async def materialize_shape(
    gateway: EmpaiaJobGateway, name: str, ead_type: str, directory: Path
) -> Path:
    """Read one drawn shape and write it as a region.

    Args:
        gateway: The job's gateway.
        name: The input's name.
        ead_type: `rectangle`, `polygon` or `circle`.
        directory: Where to write `regions.geojson`.

    Returns:
        The regions file.

    Raises:
        EmpaiaGatewayError: Not retryable if the data is invalid; retryable if
            writing fails.
    """
    data = await gateway.get_input_data(name)
    return await _write(directory, (region(data, ead_type, name),))


async def materialize_collection(
    gateway: EmpaiaJobGateway, name: str, item_type: str, directory: Path
) -> Path:
    """Read a collection of drawn shapes and write them as regions.

    Args:
        gateway: The job's gateway.
        name: The input's name.
        item_type: The items' type: `rectangle`, `polygon` or `circle`.
        directory: Where to write `regions.geojson`.

    Returns:
        The regions file.

    Raises:
        EmpaiaGatewayError: Not retryable if the data is invalid; retryable if
            writing fails.
    """
    data = await gateway.get_input_data(name)
    return await _write(directory, collection_regions(data, item_type, name))


async def _write(directory: Path, found: tuple[Region, ...]) -> Path:
    """Write regions into `directory` on a thread.

    Args:
        directory: Where to write `regions.geojson`.
        found: The regions.

    Returns:
        The regions file.
    """
    import asyncio

    target = directory / REGIONS_FILE
    await asyncio.to_thread(write_regions, target, found)
    return target
