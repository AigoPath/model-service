"""Golden outputs of the catalog's pipelines, captured on a fake slide with fake models.

A case runs one pipeline of a catalog folder the way a deployment does: the
catalog is loaded and the pipeline resolved as the control plane does, then
read back and run by the runner's replica core, with `positional_slide` for a
slide and the catalog models' fake handles. What a case gives is each output
file's decoded content, which `tests/fixtures/golden/<case>/<output>.npz`
holds exactly. Files are compared by what they say, so a rewritten pipeline
file that writes the same files passes unchanged.

Regenerate the fixtures after a change that should alter them:
`uv run python -m tests.support.golden`.
"""

from __future__ import annotations

import asyncio
import shutil
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
from shapely.geometry import Polygon

from model_service.catalog import load_catalog
from model_service.catalog.pipelines import resolve_run
from model_service.contracts.invocation import (
    InputAccessContext,
    Invocation,
    SharedPathInput,
)
from model_service.contracts.pipeline_http import PipelineRunRequest
from model_service.contracts.result import SharedArtifact
from model_service.formats import embedding_table, regions, score_grid
from model_service.pipeline_runner.replica import PipelineReplica
from model_service.pipeline_runner.settings import ReplicaSettings
from tests.components.helpers import handles_for, positional_slide
from tests.support.paths import CATALOG, REPO


if TYPE_CHECKING:
    from collections.abc import Mapping

    from model_service.contracts.result import RunResult


FIXTURES = REPO / "tests" / "fixtures" / "golden"

# Tumor purity is left out: its denominator changes on purpose.
EXCLUDED = frozenset({"tumor-purity"})

# Rectangles of level 0 painted as glass, so tissue detection skips tiles there.
GLASS = ((2400, 0, 3040, 2280), (0, 1800, 1200, 2280))

# Quadrilateral in level-0 pixels, partly over tiles, partly over glass.
REGION = Polygon([(300, 200), (1900, 350), (1700, 1500), (500, 1300)])


@dataclass(frozen=True)
class Case:
    """One pipeline run to capture.

    Attributes:
        pipeline: The pipeline's ID in the catalog.
        region: Whether the run gives `region_of_interest`.
    """

    pipeline: str
    region: bool = False

    @property
    def name(self) -> str:
        """The fixture folder's name."""
        return f"{self.pipeline}--region" if self.region else self.pipeline


CASES = (
    Case("episeg-heatmap"),
    Case("prostate-heatmap"),
    Case("prostate-heatmap", region=True),
    Case("prov-gigapath-embeddings"),
    Case("virchow2-embeddings"),
    Case("virchow2-embeddings", region=True),
)


def decode(path: Path, media_type: str) -> dict[str, np.ndarray]:
    """Everything an output file says, as arrays.

    Args:
        path: The output file.
        media_type: The media type the run reported for it.

    Returns:
        Array by name; scalars and strings are 0-d or 1-d arrays.

    Raises:
        ValueError: For a format without a decoder here.
    """
    if media_type == score_grid.FORMAT.media_type:
        grid = score_grid.read(path, media_type)
        return {
            "media_type": np.array(media_type),
            "values": grid.values,
            "scored": grid.scored,
            "level": np.array(grid.level),
            "level_size": np.array(grid.level_size),
            "cell_size": np.array(grid.cell_size),
            "mpp": np.array(grid.mpp),
        }
    if media_type == embedding_table.FORMAT.media_type:
        table = embedding_table.read(path, media_type)
        header = table.header
        return {
            "media_type": np.array(media_type),
            "coordinates": table.coordinates,
            "features": table.features,
            "model_id": np.array(header.model_id),
            "summary_names": np.array(header.summary_names),
            "slide_level": np.array(header.slide_level),
            "level_downsample": np.array(header.level_downsample),
            "slide_size": np.array([header.slide_width, header.slide_height]),
            "mpp": np.array([header.mpp_x, header.mpp_y]),
            "model_mpp": np.array(header.model_mpp),
            "tile_size": np.array(header.tile_size),
            "stride": np.array(header.stride),
        }
    raise ValueError(f"no decoder for {media_type}")


def run_case(
    case: Case, work_dir: Path, catalog: Path = CATALOG
) -> dict[str, dict[str, np.ndarray]]:
    """Run a case's pipeline from a catalog folder and decode what it wrote.

    Args:
        case: The case.
        work_dir: An empty folder; it becomes the run's shared storage.
        catalog: The catalog folder holding the pipeline and its models.

    Returns:
        The decoded content of each output file, by output name.
    """
    positional_slide(work_dir / "slide.tiff", glass=GLASS)
    inputs = {"slide": "slide.tiff"}
    if case.region:
        regions.write(work_dir / "regions.geojson", (regions.Region("r0", REGION),))
        inputs["region_of_interest"] = "regions.geojson"
    resolved = resolve_run(load_catalog(catalog), case.pipeline)
    handles = handles_for(resolved)
    replica = PipelineReplica(
        ReplicaSettings(shared_storage_roots=(work_dir,)),
        models=lambda model_id: handles[model_id],
    )
    request = PipelineRunRequest(
        invocation=Invocation(
            inputs={name: SharedPathInput(path) for name, path in inputs.items()},
            configuration=None,
            input_access=InputAccessContext("shared_storage", {"root": str(work_dir)}),
            deadline_at=datetime.now(UTC) + timedelta(minutes=10),
            output_path=None,
        ),
        pipeline=resolved.document,
    )
    result: RunResult = asyncio.run(replica.run(request))
    decoded = {}
    for name, artifact in result.outputs.items():
        assert isinstance(artifact, SharedArtifact) and artifact.media_type
        decoded[name] = decode(Path(artifact.path), artifact.media_type)
    return decoded


def store(case: Case, outputs: Mapping[str, Mapping[str, np.ndarray]]) -> None:
    """Replace a case's fixtures with the given outputs.

    Args:
        case: The case.
        outputs: Decoded content by output name.
    """
    folder = FIXTURES / case.name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for name, arrays in outputs.items():
        np.savez_compressed(folder / f"{name}.npz", **arrays)


def load(case: Case) -> dict[str, dict[str, np.ndarray]]:
    """Read a case's fixtures.

    Args:
        case: The case.

    Returns:
        Decoded content by output name.
    """
    folder = FIXTURES / case.name
    result = {}
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as stored:
            result[path.stem] = {key: stored[key] for key in stored.files}
    return result


def main() -> None:
    """Capture every case from the repo's catalog into `FIXTURES`."""
    for case in CASES:
        with TemporaryDirectory() as directory:
            outputs = run_case(case, Path(directory))
        store(case, outputs)
        size = sum(p.stat().st_size for p in (FIXTURES / case.name).iterdir())
        print(f"{case.name}: {', '.join(outputs)} ({size} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
