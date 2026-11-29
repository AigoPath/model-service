"""Pytest wiring shared by every test: live tests run only when asked for, and shared slides."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def pytest_collection_modifyitems(
    config: pytest.Config, items: Sequence[pytest.Item]
) -> None:
    """Skip `live` tests unless the run selects them with `-m live`.

    Args:
        config: The pytest configuration, holding the `-m` expression.
        items: The collected tests.
    """
    if "live" in (config.option.markexpr or ""):
        return
    skip = pytest.mark.skip(reason="live test; select it with `-m live`")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def positional(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`positional_slide` with its defaults: five levels, no glass."""
    from tests.components.helpers import positional_slide

    return positional_slide(tmp_path_factory.mktemp("positional") / "slide.tiff")


@pytest.fixture(scope="session")
def pyramid(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`positional_slide` with `GLASS` painted on, for tissue detection to skip."""
    from tests.components.helpers import GLASS, positional_slide

    return positional_slide(
        tmp_path_factory.mktemp("pyramid") / "slide.tiff", glass=GLASS
    )


@pytest.fixture(scope="session")
def tissue_slide(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`fake_slide`: 256 x 256 px at 0.5 µm/px, a pink disc on glass."""
    from tests.components.helpers import fake_slide

    return fake_slide(tmp_path_factory.mktemp("tissue") / "slide.tiff")
