"""The value types this repo knows, found by scanning the package.

Every module of the scanned package that declares a `VALUE_TYPE` is a value
type; nothing lists them by hand.
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import replace

from model_service.formats.known import format_of
from model_service.value_types.declaration import ValueType, ValueTypeError


def scan(package: str) -> dict[str, ValueType]:
    """Import every module of a package and collect the types they declare.

    Args:
        package: The dotted name of the package.

    Returns:
        The types by name.

    Raises:
        ValueTypeError: If two modules declare one name.
    """
    module = importlib.import_module(package)
    found: dict[str, ValueType] = {}
    for info in sorted(pkgutil.iter_modules(module.__path__), key=lambda m: m.name):
        imported = importlib.import_module(f"{package}.{info.name}")
        declared = getattr(imported, "VALUE_TYPE", None)
        if not isinstance(declared, ValueType):
            continue
        if declared.name in found:
            raise ValueTypeError(
                f"value type {declared.name!r} is declared by both "
                f"{found[declared.name].module} and {imported.__name__}"
            )
        found[declared.name] = replace(declared, module=imported.__name__)
    return found


VALUE_TYPES = scan("model_service.value_types")


def get(name: str) -> ValueType:
    """Look up a value type by name.

    Args:
        name: The type's name.

    Returns:
        The type.

    Raises:
        ValueTypeError: If no module declares that name.
    """
    try:
        return VALUE_TYPES[name]
    except KeyError:
        known = ", ".join(sorted(VALUE_TYPES))
        raise ValueTypeError(f"no value type {name!r}. Known: {known}") from None


def of_format(name: str) -> ValueType | None:
    """The value type a data format holds.

    Args:
        name: The format's name, e.g. `score_grid`.

    Returns:
        The type written in that format, or None if no type is.
    """
    return next((t for t in VALUE_TYPES.values() if t.format == name), None)


def of_media_type(media_type: str) -> ValueType | None:
    """The value type a stored output's media type holds.

    Args:
        media_type: The stored output's media type.

    Returns:
        The type written in that format, or None if the media type is of no
        known format, or no type is written in it.
    """
    found = format_of(media_type)
    return None if found is None else of_format(found.name)
