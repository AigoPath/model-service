"""Check control-plane settings: names the chart sets, seconds and policy bounds."""

from __future__ import annotations

import unittest
from datetime import timedelta
from pathlib import Path
from typing import Any

from model_service.control_plane.scheduler.settings import SchedulerSettings


# Environment names are aliases, which the pydantic plugin's __init__ omits.
REQUIRED: dict[str, Any] = {
    "DATABASE_URL": "postgresql://unused",
    "PROVIDER_CONTEXT_KEY": "synthetic-key",
    "RAY_SERVE_ORIGIN": "http://ray-serve",
}


def load(**values: Any) -> SchedulerSettings:
    return SchedulerSettings(**{**REQUIRED, **values})


class SchedulerSettingsTests(unittest.TestCase):
    def test_environment_names_and_string_seconds_are_read(self) -> None:
        settings = load(
            MODEL_CATALOG_DIR="/etc/catalog",
            CATALOG_RELOAD_SECONDS="2",
            SHARED_STORAGE_ROOTS=["/mnt/data", "/mnt/projects"],
            LEASE_SECONDS="12.5",
            PER_MODEL_LIMIT="2",
            MAX_CONCURRENT_EXECUTIONS="8",
        )

        self.assertEqual(settings.model_catalog_dir, Path("/etc/catalog"))
        self.assertEqual(settings.catalog_reload_seconds, 2)
        self.assertEqual(
            settings.shared_storage_roots, (Path("/mnt/data"), Path("/mnt/projects"))
        )
        self.assertEqual(settings.lease_duration, timedelta(seconds=12.5))
        self.assertEqual(settings.per_model_limit, 2)
        self.assertEqual(settings.max_concurrent_executions, 8)

    def test_unset_shared_storage_roots_deny_shared_storage(self) -> None:
        self.assertEqual(load().shared_storage_roots, ())

    def test_a_maximum_below_its_initial_value_is_rejected(self) -> None:
        for overrides in (
            {"INITIAL_BACKOFF_SECONDS": "301"},
            {"DEFAULT_DEADLINE_SECONDS": "86401"},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                load(**overrides)


if __name__ == "__main__":
    unittest.main()
