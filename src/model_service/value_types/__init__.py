"""Value types: what kind of data a pipeline's value is.

A value type names a kind of data (`image`, `scores`, `embedding`, ...) and
links to the data format and the raw-route encoding that go with it. What an
item carries beside its data is typed on `components.Items`. One light module per type declares a
`VALUE_TYPE`; the scan in `known.py` finds them, like formats and components,
so adding a type is adding a module. `Value` in `components` carries only the
name, because components must not import this package.
"""

from model_service.value_types.declaration import ValueType, ValueTypeError
from model_service.value_types.known import (
    VALUE_TYPES,
    get,
    of_format,
    of_media_type,
    scan,
)
from model_service.value_types.raw import RawEncoding, RawReply


__all__ = [
    "VALUE_TYPES",
    "RawEncoding",
    "RawReply",
    "ValueType",
    "ValueTypeError",
    "get",
    "of_format",
    "of_media_type",
    "scan",
]
