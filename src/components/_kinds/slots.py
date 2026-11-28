"""Slots: the places in catalog files where a component can be named.

Each is defined beside its kind; this module gathers them under one name.
"""

from components._kinds.chained import OUTPUTS, STEPS
from components._kinds.converter import EMPAIA_INPUTS
from components._kinds.loader import LOADER
from components._kinds.publisher import EMPAIA_OUTPUTS
from components._kinds.runtime import RUNTIME
from components._kinds.sink import SINKS
from components._kinds.slot import Slot
from components._kinds.source import SOURCE
from components._kinds.step import MAP_STEPS, POST, PRE


__all__ = [
    "EMPAIA_INPUTS",
    "EMPAIA_OUTPUTS",
    "LOADER",
    "MAP_STEPS",
    "OUTPUTS",
    "POST",
    "PRE",
    "RUNTIME",
    "SINKS",
    "SOURCE",
    "STEPS",
    "Slot",
]
