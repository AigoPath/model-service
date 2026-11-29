"""Every registered component passes its kind's conformance suite.

The repo's registry is checked as it grows, with the test-only components
beside it. A loader or runtime without an entry in `helpers/offline.py` is
skipped by name after its declaration passes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from model_service.registry import Registry, default_registry
from tests.components.helpers import conformance


if TYPE_CHECKING:
    from pathlib import Path

    from components import Component


COMPONENTS = [*default_registry(), *Registry.scan("tests.support.components")]


@pytest.mark.parametrize(
    "component", COMPONENTS, ids=[f"{c.__module__}:{c.name}" for c in COMPONENTS]
)
def test_the_component_conforms(component: type[Component], tmp_path: Path) -> None:
    assert conformance.check(component, tmp_path) == []
    if conformance.declaration_only(component):
        pytest.skip(
            f"{component.kind} `{component.name}` has no entry in "
            "tests/components/helpers/offline.py; only its declaration was checked"
        )
