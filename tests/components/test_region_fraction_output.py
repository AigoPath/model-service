"""`region_fraction` output: positive tissue over tissue, per region of a stitched map.

Polygons sit at known places over a slide whose tissue the run detects; the
expected shares are counted from the tissue mask's own pixels with plain
slicing, on boxes aligned to its pixels and to the map's cells, so the numbers
do not depend on how Otsu drew the edges. Glass inside a polygon must stay out
of the denominator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from shapely import Polygon, box

from components import Destination, Items, Placement, RunContext, Value
from components.outputs.region_fraction import RegionFraction
from model_service.formats import region_values, regions
from model_service.formats.regions import Region
from tests.components.helpers import fake_slide, positional_slide


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="module")
def disc(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """256 x 256 px of tissue in a disc on glass; tissue is detected at level 0."""
    return fake_slide(tmp_path_factory.mktemp("disc") / "slide.tiff")


@pytest.fixture(scope="module")
def coarse(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """2048 x 2048 px with glass at two corners; tissue is detected on a level 32x coarser."""
    return positional_slide(
        tmp_path_factory.mktemp("coarse") / "slide.tiff",
        size=(2048, 2048),
        downsamples=(1, 32),
        glass=[(0, 0, 512, 512), (1536, 1024, 2048, 2048)],
    )


def a_fraction(**options: Any) -> RegionFraction:
    built = RegionFraction.from_options(options)
    assert isinstance(built, RegionFraction)
    return built


def measured(
    tmp_path: Path,
    slide: Path,
    cells: np.ndarray,
    placement: Placement,
    shapes: list[Any] | None,
    scored: np.ndarray | None = None,
    **options: Any,
) -> tuple[list[tuple[str, float | None]], np.ndarray]:
    """Run the output on a map; also return the tissue mask the run detected."""
    inputs = {"slide": slide}
    if shapes is not None:
        path = tmp_path / "regions.geojson"
        regions.write(path, tuple(Region(f"r{i}", s) for i, s in enumerate(shapes)))
        inputs["region_of_interest"] = path
    item = Items.one(
        cells, placement, meta={} if scored is None else {"scored": scored}
    )
    output = a_fraction(**options)
    with RunContext(tmp_path, inputs) as run:
        output.open(
            Destination("purity", tmp_path),
            Value("scores", "float32", cells.shape, "one"),
            run,
            None,
        )
        output.add(item)
        written = output.close()
        tissue = run.tissue().pixels
    assert written == tmp_path / "purity.json"
    return [(r.id, r.value) for r in region_values.read(written)], tissue


# Cells of 2 level pixels, the left half (columns below 64, x below 128) positive.
HALF = Placement(0, 0, 0, 256, 256, 1.0, 0.5)


def left_half(score: float = 0.9) -> np.ndarray:
    cells = np.zeros((1, 128, 128), np.float32)
    cells[0, :, :64] = score
    return cells


def test_glass_inside_a_polygon_is_not_in_the_denominator(
    tmp_path: Path, disc: Path
) -> None:
    found, tissue = measured(
        tmp_path, disc, left_half(), HALF, [box(40, 100, 140, 150)]
    )

    inside = tissue[100:150, 40:140]
    positive = tissue[100:150, 40:128]
    assert 0 < inside.sum() < inside.size  # the box holds glass at its left edge
    assert found == [("r0", positive.sum() / inside.sum())]
    assert found[0][1] != positive.sum() / inside.size


def test_each_region_gets_its_own_share_in_the_regions_order(
    tmp_path: Path, disc: Path
) -> None:
    found, tissue = measured(
        tmp_path,
        disc,
        left_half(),
        HALF,
        [box(60, 60, 200, 200), box(0, 0, 64, 64), box(130, 100, 200, 160)],
    )

    first = tissue[60:200, 60:200]
    left = tissue[60:200, 60:128]
    assert [name for name, _ in found] == ["r0", "r1", "r2"]
    assert found[0][1] == left.sum() / first.sum()
    # Glass only: no tissue to measure, so no value, not zero.
    assert tissue[0:64, 0:64].sum() == 0
    assert found[1][1] is None
    # Right of the positive half.
    assert found[2][1] == 0.0


def test_a_hole_in_a_polygon_is_left_out_of_both_counts(
    tmp_path: Path, disc: Path
) -> None:
    ring = Polygon(
        [(60, 60), (200, 60), (200, 200), (60, 200)],
        [[(100, 100), (150, 100), (150, 150), (100, 150)]],
    )

    found, tissue = measured(tmp_path, disc, left_half(), HALF, [ring])

    outer = tissue[60:200, 60:200].sum() - tissue[100:150, 100:150].sum()
    left = tissue[60:200, 60:128].sum() - tissue[100:150, 100:128].sum()
    assert found == [("r0", left / outer)]


def test_a_region_off_the_slide_has_no_value(tmp_path: Path, disc: Path) -> None:
    found, _ = measured(tmp_path, disc, left_half(), HALF, [box(500, 500, 600, 600)])

    assert found == [("r0", None)]


def test_without_regions_the_whole_slide_is_one_region(
    tmp_path: Path, disc: Path
) -> None:
    found, tissue = measured(tmp_path, disc, left_half(), HALF, None)

    assert found == [("slide", tissue[:, :128].sum() / tissue.sum())]


def test_the_score_at_the_threshold_counts_and_a_lower_one_does_not(
    tmp_path: Path, disc: Path
) -> None:
    shapes = [box(60, 60, 200, 200)]

    at, _ = measured(tmp_path, disc, left_half(0.5), HALF, shapes, threshold=0.5)
    above, _ = measured(tmp_path, disc, left_half(0.5), HALF, shapes, threshold=0.51)

    assert at[0][1] is not None
    assert at[0][1] > 0
    assert above == [("r0", 0.0)]


def test_cells_no_tile_scored_are_not_positive_but_their_tissue_still_counts(
    tmp_path: Path, disc: Path
) -> None:
    scored = np.ones((128, 128), bool)
    scored[:, :32] = False  # x below 64 was never scored

    found, tissue = measured(
        tmp_path, disc, left_half(), HALF, [box(40, 100, 140, 150)], scored
    )

    assert found == [
        ("r0", tissue[100:150, 64:128].sum() / tissue[100:150, 40:140].sum())
    ]


def test_a_map_finer_than_the_tissue_mask_is_compared_on_its_own_cells(
    tmp_path: Path, coarse: Path
) -> None:
    # Tissue pixels are 32 level-0 pixels wide; cells are 16, positive left of x = 1024.
    placement = Placement(0, 0, 0, 2048, 2048, 1.0, 1 / 16)
    cells = np.zeros((1, 128, 128), np.float32)
    cells[0, :, :64] = 1.0

    found, tissue = measured(
        tmp_path, coarse, cells, placement, [box(256, 512, 1536, 1024)]
    )

    inside = tissue[16:32, 8:48]
    positive = tissue[16:32, 8:32]
    assert 0 < positive.sum() < inside.sum()
    assert found == [("r0", positive.sum() / inside.sum())]


def test_a_map_coarser_than_the_tissue_mask_is_compared_on_the_tissue_pixels(
    tmp_path: Path, coarse: Path
) -> None:
    # Cells are 128 level-0 pixels wide (4 tissue pixels), positive below y = 1024.
    placement = Placement(0, 0, 0, 2048, 2048, 1.0, 1 / 128)
    cells = np.zeros((1, 16, 16), np.float32)
    cells[0, :8, :] = 1.0

    found, tissue = measured(
        tmp_path, coarse, cells, placement, [box(256, 640, 1792, 1408)]
    )

    inside = tissue[20:44, 8:56]
    positive = tissue[20:32, 8:56]
    assert 0 < positive.sum() < inside.sum()
    assert found == [("r0", positive.sum() / inside.sum())]


def test_a_map_on_a_coarser_level_is_placed_by_its_level_zero_corner(
    tmp_path: Path, disc: Path
) -> None:
    # Level 1 is 2x coarser; the map starts at level pixel (16, 8), so level-0 (32, 16),
    # and its cells are 4 level-0 pixels wide: 64 cells span x 32..288, positive below x = 160.
    placement = Placement(1, 16, 8, 128, 128, 2.0, 0.5)
    cells = np.zeros((1, 64, 64), np.float32)
    cells[0, :, :32] = 1.0

    found, tissue = measured(tmp_path, disc, cells, placement, [box(64, 64, 220, 220)])

    assert found == [
        ("r0", tissue[64:220, 64:160].sum() / tissue[64:220, 64:220].sum())
    ]


def test_the_output_reads_the_tissue_and_may_read_the_regions() -> None:
    output = a_fraction()

    assert output.reads() == {"tissue"}
    assert output.inputs() == {"region_of_interest": False}


def test_the_output_takes_one_single_channel_map_and_writes_region_values() -> None:
    taken = Value("scores", "float32", (1, 30, 40), "one", resolution=0.5)

    contract = a_fraction().link(taken)

    assert contract.takes.fits(taken)
    assert contract.gives == Value("region_values", "object", (), "one")
    assert not contract.takes.fits(Value("scores", "float32", (2, 30, 40), "one"))
    assert not contract.takes.fits(Value("scores", "float32", (1, 30, 40)))
