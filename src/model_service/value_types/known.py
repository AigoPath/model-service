"""The value types this repo knows, found by scanning the package.

Every module of the scanned package that declares a `VALUE_TYPE` is a value
type; nothing lists them by hand.
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import replace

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
