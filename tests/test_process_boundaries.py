"""Each process imports only its own packages: the control plane never loads Ray, replicas never load it.

The processes: the control plane (`control_plane/`), the generic model host
(`model_host/`) and the pipeline runner (`pipeline_runner/`); `catalog/`,
`registry/` and `contracts/` are shared and stay light, and so does the
top-level `components` package every process scans, with its value types.
`components` imports nothing from `model_service` at run time, inside functions
included, except `components/providers/`, whose EMPAIA converters and
publishers adapt the provider's gateway.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path


SRC = Path(__file__).resolve().parents[1] / "src"
CATALOG = SRC.parent / "catalog"


def loaded_modules(module: str, then: str = "") -> set[str]:
    """Import `module` in a fresh interpreter, run `then`, and list every module loaded."""
    script = "; ".join(
        filter(
            None,
            [
                f"import json, sys, {module}",
                then,
                "print(json.dumps(sorted(sys.modules)))",
            ],
        )
    )
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return set(json.loads(result.stdout.splitlines()[-1]))


def runtime_imports(path: Path) -> list[str]:
    """The modules a file imports outside `if TYPE_CHECKING:` blocks, at any depth."""
    found: list[str] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING":
            for child in node.orelse:
                visit(child)
            return
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append(node.module)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(ast.parse(path.read_text()))
    return found


def under(modules: set[str], *packages: str) -> list[str]:
    """The modules that are one of `packages` or inside them."""
    return sorted(
        m for m in modules for p in packages if m == p or m.startswith(p + ".")
    )


class ProcessBoundaryTests(unittest.TestCase):
    def test_the_control_plane_loads_no_ray_and_no_replica_code(self) -> None:
        modules = loaded_modules("model_service.control_plane.app_factory")

        self.assertEqual(
            under(
                modules,
                "ray",
                "onnxruntime",
                "torch",
                "timm",
                "mlflow",
                "ratiopath",
                "pyvips",
                "openslide",
                "model_service.model_host.serve",
                "model_service.pipeline_runner",
                "components.slides",
            ),
            [],
        )

    def test_every_component_and_the_catalog_load_without_heavy_libraries(
        self,
    ) -> None:
        """The control plane validates catalogs, so component declarations must stay light."""
        modules = loaded_modules(
            "model_service.catalog, model_service.registry",
            then=(
                "model_service.registry.default_registry(); "
                f"model_service.catalog.load_catalog(__import__('pathlib').Path({str(CATALOG)!r}))"
            ),
        )

        self.assertEqual(
            under(
                modules,
                "ray",
                "onnxruntime",
                "torch",
                "timm",
                "mlflow",
                "openslide",
                "pyvips",
                "ratiopath",
                "h5py",
            ),
            [],
        )

    def test_the_kind_base_classes_load_without_the_service(self) -> None:
        """A component imports its kind; that must not pull in the plumbing."""
        modules = loaded_modules("components")

        self.assertEqual(under(modules, "model_service"), [])

    def test_components_never_import_the_service_outside_providers(self) -> None:
        root = SRC / "components"
        offenders = [
            f"{path.relative_to(SRC)}: {module}"
            for path in sorted(root.rglob("*.py"))
            if not path.is_relative_to(root / "providers")
            for module in runtime_imports(path)
            if module == "model_service" or module.startswith("model_service.")
        ]

        self.assertEqual(offenders, [])

    def test_the_value_types_load_without_heavy_libraries(self) -> None:
        """The catalog checks values by type name, so the scan must stay light."""
        modules = loaded_modules("components.value_types")

        self.assertEqual(
            under(
                modules,
                "ray",
                "onnxruntime",
                "torch",
                "timm",
                "mlflow",
                "openslide",
                "pyvips",
                "ratiopath",
                "h5py",
                "shapely",
                "model_service",
            ),
            [],
        )

    def test_the_replicas_load_no_control_plane_code(self) -> None:
        for serve in ("pipeline_runner", "model_host"):
            with self.subTest(serve):
                modules = loaded_modules(f"model_service.{serve}.serve")
                self.assertEqual(under(modules, "model_service.control_plane"), [])

    def test_the_model_replica_loads_no_runner_or_slide_code(self) -> None:
        modules = loaded_modules("model_service.model_host.serve")

        self.assertEqual(
            under(
                modules,
                "model_service.pipeline_runner",
                "components.slides",
                "openslide",
                "pyvips",
            ),
            [],
        )

    def test_the_model_host_core_loads_without_ray(self) -> None:
        """Only the Serve wrapper needs Ray; the chart's tests and tools use the rest."""
        modules = loaded_modules(
            "model_service.model_host.deployment, model_service.model_host.host"
        )

        self.assertEqual(
            under(
                modules,
                "ray",
                "onnxruntime",
                "torch",
                "mlflow",
                "model_service.control_plane",
            ),
            [],
        )

    def test_the_pipeline_runner_core_loads_without_ray(self) -> None:
        """Only its Serve wrapper may need Ray; slide libraries load per run."""
        modules = loaded_modules("model_service.pipeline_runner")

        self.assertEqual(
            under(
                modules,
                "ray",
                "onnxruntime",
                "torch",
                "openslide",
                "pyvips",
                "ratiopath",
                "model_service.control_plane",
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
