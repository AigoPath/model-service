"""The validity band: which windows pass.

Windows are on `positional_slide`'s levels: level 1 is 1600 x 1200 at a
downsample of 1.9, level 3 is 190 x 142 at 16, level 4 is 95 x 71 at 32. The
tests on round downsamples (`on(level, ...)`) use a 1000 x 1000 level 0, a
500 x 500 level 1 and so on. Expected windows are worked out by hand from the
rule, not by calling the code under test again.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from shapely import box

from components import Placement, Validity


MPP = (0.25, 0.25)
LEVEL_1_WHOLE = Placement(1, 0, 0, 1600, 1200, 1.9, (1600, 1200), MPP)
LEVEL_3_WHOLE = Placement(3, 0, 0, 190, 142, 16.0, (190, 142), MPP)
LEVEL_4_WHOLE = Placement(4, 0, 0, 95, 71, 32.0, (95, 71), MPP)


def tile(x: int, y: int, size: int = 200) -> Placement:
    return replace(LEVEL_1_WHOLE, x=x, y=y, width=size, height=size)


def on(
    level: int, x: int, y: int, width: int, height: int, scale: float = 1.0
) -> Placement:
    """A window of a level whose downsample is `2 ** level` of a 1000 px level 0."""
    downsample = 2**level
    size = 1000 // downsample
    return Placement(
        level, x, y, width, height, float(downsample), (size, size), MPP, scale
    )


def raster(shape: tuple[int, int], rows: slice, columns: slice) -> np.ndarray:
    pixels = np.zeros(shape, bool)
    pixels[rows, columns] = True
    return pixels


def test_a_band_with_no_layers_and_no_regions_passes_everything() -> None:
    band = Validity()

    assert band.passes(tile(0, 0), 0.0)
    assert band.passes(tile(0, 0), 0.99)


def test_narrowing_leaves_the_band_it_started_from_alone() -> None:
    band = Validity()

    narrowed = band.narrow_raster(np.zeros((12, 16), bool), LEVEL_1_WHOLE)

    assert band.layers == ()
    assert len(narrowed.layers) == 1
    assert band.passes(tile(0, 0)) and not narrowed.passes(tile(0, 0))


class TestRasterWindow:
    def test_the_share_of_valid_pixels_must_be_strictly_above_the_minimum(self) -> None:
        # 120 x 160 over 1200 x 1600: a tile at (300, 300) is columns 30:50 and
        # rows 30:50, of which columns 40:50 are valid, so half.
        band = Validity().narrow_raster(
            raster((120, 160), slice(None), slice(40, 100)), LEVEL_1_WHOLE
        )

        assert band.passes(tile(300, 300), 0.49)
        assert not band.passes(tile(300, 300), 0.5)

    def test_zero_asks_for_any_valid_pixel(self) -> None:
        band = Validity().narrow_raster(
            raster((120, 160), slice(None), slice(49, 50)), LEVEL_1_WHOLE
        )

        assert band.passes(tile(300, 300), 0.0)
        assert band.passes(tile(300, 300), 0.04)
        assert not band.passes(tile(300, 300), 0.05)
        assert not band.passes(tile(0, 0), 0.0)

    @pytest.mark.parametrize(
        ("column", "passes"),
        [(30, False), (31, True), (50, True), (51, False)],
    )
    def test_origin_and_size_are_scaled_and_truncated_separately(
        self, column: int, passes: bool
    ) -> None:
        # 121 x 161 over 1200 x 1600 is 0.100625 columns per pixel. The tile at
        # x=317, 200 wide, starts at column int(31.9) = 31 and is int(20.125)
        # = 20 columns wide: columns 31:51. Truncating the far edge would give
        # 31:52, rounding the origin 32:52.
        band = Validity().narrow_raster(
            raster((121, 161), slice(30, 50), slice(column, column + 1)), LEVEL_1_WHOLE
        )

        assert band.passes(tile(317, 300)) is passes

    @pytest.mark.parametrize(("column", "passes"), [(18, True), (19, False)])
    def test_an_origin_left_of_the_raster_is_floored(
        self, column: int, passes: bool
    ) -> None:
        # 0.1 columns per pixel: the tile at x=-5 starts at column floor(-0.5)
        # = -1 and is 20 columns wide, so it reads columns 0:19. Truncating the
        # origin to 0 would read 0:20.
        band = Validity().narrow_raster(
            raster((120, 160), slice(None), slice(column, column + 1)), LEVEL_1_WHOLE
        )

        assert band.passes(tile(-5, 300)) is passes

    def test_a_window_too_small_to_hold_a_raster_pixel_does_not_pass(self) -> None:
        band = Validity().narrow_raster(np.ones((12, 16), bool), LEVEL_1_WHOLE)

        # 0.01 columns per pixel: a 50 px tile is int(0.5) = 0 columns wide.
        assert not band.passes(tile(300, 300, 50))

    def test_a_window_off_the_raster_does_not_pass(self) -> None:
        band = Validity().narrow_raster(np.ones((120, 160), bool), LEVEL_1_WHOLE)

        assert band.passes(tile(1500, 1100))
        assert not band.passes(tile(1700, 1100))
        assert not band.passes(tile(-300, 0))

    def test_a_raster_on_another_level_is_read_in_its_own_pixels(self) -> None:
        # Level 3 at half scale is 32 level-0 pixels a column. The tile at
        # level 1 (300, 300), 200 wide, starts at level-0 570: column 17, and
        # is int(200 * 95 / 1600) = 11 columns wide: columns 17:28.
        for column, passes in [(16, False), (17, True), (27, True), (28, False)]:
            band = Validity().narrow_raster(
                raster((71, 95), slice(None), slice(column, column + 1)),
                LEVEL_3_WHOLE,
            )

            assert band.passes(tile(300, 300)) is passes, column

    def test_a_raster_over_part_of_the_slide_is_offset_by_its_origin(self) -> None:
        # Level 1 pixels 400..800 across, 10 px per raster pixel: the tile at
        # x=500 starts 100 px in, at column 10, and is 20 columns wide.
        part = replace(LEVEL_1_WHOLE, x=400, y=400, width=400, height=400)
        band = Validity().narrow_raster(
            raster((40, 40), slice(None), slice(30, 31)), part
        )

        assert not band.passes(tile(500, 500))
        assert band.passes(tile(520, 500))


class TestLayersAreNotMixed:
    def test_each_layer_is_asked_at_its_own_scale(self) -> None:
        # The tile is columns 30:50 in the level-1 raster and 17:28 in the
        # level-3 one. The first is valid on the left half of the window (30:40),
        # the second on the right half (22:28).
        coarse = raster((71, 95), slice(None), slice(22, 28))
        fine = raster((120, 160), slice(None), slice(30, 40))
        band = (
            Validity()
            .narrow_raster(fine, LEVEL_1_WHOLE)
            .narrow_raster(coarse, LEVEL_3_WHOLE)
        )

        # Each layer is half valid in its window; one raster of their AND
        # would be empty there.
        assert band.passes(tile(300, 300), 0.4)
        assert not band.passes(tile(300, 300), 0.5)

    def test_every_layer_must_say_yes(self) -> None:
        everywhere = np.ones((120, 160), bool)
        nowhere = np.zeros((71, 95), bool)

        band = (
            Validity()
            .narrow_raster(everywhere, LEVEL_1_WHOLE)
            .narrow_raster(nowhere, LEVEL_3_WHOLE)
        )

        assert not band.passes(tile(300, 300))


class TestRegions:
    def test_a_window_passes_only_if_it_shares_area_with_a_region(self) -> None:
        # Level 2.0: this tile is level-0 200..400 on both axes.
        window = on(1, 100, 100, 100, 100)

        assert not Validity().narrow_regions([box(400, 200, 800, 600)]).passes(window)
        assert Validity().narrow_regions([box(399, 200, 800, 600)]).passes(window)
        assert not Validity().narrow_regions([box(0, 0, 100, 100)]).passes(window)
        assert not Validity().narrow_regions(()).passes(window)

    def test_the_minimum_share_does_not_apply_to_regions(self) -> None:
        window = on(1, 100, 100, 100, 100)

        band = Validity().narrow_regions([box(399, 399, 800, 800)])

        assert band.passes(window, 0.9)

    def test_narrowing_by_regions_twice_keeps_what_both_cover(self) -> None:
        band = (
            Validity()
            .narrow_regions([box(0, 0, 500, 500)])
            .narrow_regions([box(400, 400, 900, 900)])
        )

        assert not band.passes(on(0, 200, 200, 100, 100))
        assert band.passes(on(0, 450, 450, 100, 100))
        assert not band.passes(on(0, 500, 500, 100, 100))
        assert not band.passes(on(0, 600, 600, 100, 100))

    def test_regions_and_a_raster_must_both_say_yes(self) -> None:
        inside = box(400, 400, 800, 800)
        window = on(0, 450, 450, 100, 100)
        elsewhere = on(0, 0, 0, 100, 100)
        whole = on(0, 0, 0, 1000, 1000)
        valid_here = raster((100, 100), slice(40, 60), slice(40, 60))
        band = Validity().narrow_regions([inside]).narrow_raster(valid_here, whole)

        assert band.passes(window)
        assert not band.passes(elsewhere)
        valid_far = raster((100, 100), slice(0, 10), slice(0, 10))
        assert (
            not Validity()
            .narrow_regions([inside])
            .narrow_raster(valid_far, whole)
            .passes(window)
        )


class TestRealLevelSizes:
    # Level 4 of the slide is 95 x 71 pixels and level 1 is 1600 x 1200: along y
    # a raster pixel is 1200 / 71 = 16.9 level-1 pixels, not the 32 / 1.9 = 16.84
    # that the downsamples give.
    COARSE = LEVEL_4_WHOLE

    def window(self, y: int) -> Placement:
        return tile(0, y)

    def test_the_levels_real_sizes_decide_which_rows_a_window_reads(self) -> None:
        # At y = 590 the window starts at row int(590 * 71 / 1200) = 34 and is
        # int(200 * 71 / 1200) = 11 rows tall: rows 34..45. By the downsample
        # ratio it would start at int(590 / 16.84) = 35.
        for row, passes in [(33, False), (34, True), (44, True), (45, False)]:
            pixels = np.zeros((71, 95), bool)
            pixels[row, :] = True
            band = Validity().narrow_raster(pixels, self.COARSE)

            assert band.passes(self.window(590)) is passes, row


def test_the_placement_of_a_map_follows_its_cells_not_the_level() -> None:
    padded = on(0, 10, 20, 1000, 700, 0.25)

    over = padded.over(rows=200, columns=300)

    assert (over.width, over.height) == (1200, 800)
    assert (over.level, over.x, over.y, over.scale) == (0, 10, 20, 0.25)
