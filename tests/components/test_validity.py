"""The validity band: which windows pass and which pixels of a map are valid.

Windows are on `positional_slide`'s levels: level 1 is 1600 x 1200 at a
downsample of 1.9, level 3 is 190 x 142 at 16. Expected windows are worked out
by hand from the rule, not by calling the code under test again.
"""

from __future__ import annotations

import numpy as np
import pytest
from shapely import box

from components import Placement, Validity


LEVEL_1 = {"level": 1, "downsample": 1.9}
LEVEL_1_WHOLE = Placement(1, 0, 0, 1600, 1200, 1.9)
LEVEL_3_WHOLE = Placement(3, 0, 0, 190, 142, 16.0)


def tile(x: int, y: int, size: int = 200) -> Placement:
    return Placement(x=x, y=y, width=size, height=size, **LEVEL_1)


def raster(shape: tuple[int, int], rows: slice, columns: slice) -> np.ndarray:
    pixels = np.zeros(shape, bool)
    pixels[rows, columns] = True
    return pixels


def test_a_band_with_no_layers_and_no_regions_passes_everything() -> None:
    band = Validity()

    assert band.passes(tile(0, 0), 0.0)
    assert band.passes(tile(0, 0), 0.99)
    assert band.pixels(tile(0, 0), (3, 4)).all()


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
        part = Placement(1, 400, 400, 400, 400, 1.9)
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
        window = Placement(1, 100, 100, 100, 100, 2.0)

        assert not Validity().narrow_regions([box(400, 200, 800, 600)]).passes(window)
        assert Validity().narrow_regions([box(399, 200, 800, 600)]).passes(window)
        assert not Validity().narrow_regions([box(0, 0, 100, 100)]).passes(window)
        assert not Validity().narrow_regions(()).passes(window)

    def test_the_minimum_share_does_not_apply_to_regions(self) -> None:
        window = Placement(1, 100, 100, 100, 100, 2.0)

        band = Validity().narrow_regions([box(399, 399, 800, 800)])

        assert band.passes(window, 0.9)

    def test_narrowing_by_regions_twice_keeps_what_both_cover(self) -> None:
        band = (
            Validity()
            .narrow_regions([box(0, 0, 500, 500)])
            .narrow_regions([box(400, 400, 900, 900)])
        )

        assert not band.passes(Placement(0, 200, 200, 100, 100, 1.0))
        assert band.passes(Placement(0, 450, 450, 100, 100, 1.0))
        assert not band.passes(Placement(0, 500, 500, 100, 100, 1.0))
        assert not band.passes(Placement(0, 600, 600, 100, 100, 1.0))

    def test_regions_and_a_raster_must_both_say_yes(self) -> None:
        inside = box(400, 400, 800, 800)
        window = Placement(0, 450, 450, 100, 100, 1.0)
        elsewhere = Placement(0, 0, 0, 100, 100, 1.0)
        whole = Placement(0, 0, 0, 1000, 1000, 1.0)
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


class TestPixels:
    # A map of 5 x 10 cells over level-1 pixels x 100..300, y 50..150, 20 px a
    # cell: cell (r, c) has its centre at x = 110 + 20 c, y = 60 + 20 r, which
    # is 220 + 40 c and 120 + 40 r in level-0 pixels.
    MAP = Placement(1, 100, 50, 200, 100, 2.0, 0.1)
    SHAPE = (5, 10)
    CENTRE_X = 110 + 20 * np.arange(10)
    CENTRE_Y = 60 + 20 * np.arange(5)

    def test_a_raster_is_read_at_the_centres_of_the_cells(self) -> None:
        # 10 px a raster pixel, over the level: valid for x in [100, 250).
        band = Validity().narrow_raster(
            raster((30, 40), slice(None), slice(10, 25)),
            Placement(1, 0, 0, 400, 300, 2.0),
        )

        valid = band.pixels(self.MAP, self.SHAPE)

        expected = np.broadcast_to(
            (self.CENTRE_X >= 100) & (self.CENTRE_X < 250), self.SHAPE
        )
        np.testing.assert_array_equal(valid, expected)
        assert valid.sum() == 7 * 5

    def test_layers_at_other_levels_are_each_read_in_their_own_pixels(self) -> None:
        near = raster((30, 40), slice(None), slice(10, 25))
        # Level 2 is 4.0: its 20 x 15 raster pixels are 20 level-1 pixels each
        # over the 400 x 300 the level spans, valid for y in [80, 180).
        far = raster((15, 20), slice(4, 9), slice(None))
        band = (
            Validity()
            .narrow_raster(near, Placement(1, 0, 0, 400, 300, 2.0))
            .narrow_raster(far, Placement(2, 0, 0, 200, 150, 4.0))
        )

        valid = band.pixels(self.MAP, self.SHAPE)

        rows = (self.CENTRE_Y >= 80) & (self.CENTRE_Y < 180)
        columns = (self.CENTRE_X >= 100) & (self.CENTRE_X < 250)
        np.testing.assert_array_equal(valid, rows[:, None] & columns[None, :])

    def test_cells_a_raster_does_not_reach_are_not_valid(self) -> None:
        reaches = Placement(1, 200, 0, 200, 300, 2.0)
        band = Validity().narrow_raster(np.ones((30, 20), bool), reaches)

        valid = band.pixels(self.MAP, self.SHAPE)

        np.testing.assert_array_equal(
            valid, np.broadcast_to(self.CENTRE_X >= 200, self.SHAPE)
        )

    def test_regions_cover_the_cells_whose_centre_is_inside(self) -> None:
        band = Validity().narrow_regions([box(310, 110, 490, 290)])

        valid = band.pixels(self.MAP, self.SHAPE)

        x0, y0 = 2 * self.CENTRE_X, 2 * self.CENTRE_Y
        expected = ((x0 > 310) & (x0 < 490))[None, :] & ((y0 > 110) & (y0 < 290))[
            :, None
        ]
        np.testing.assert_array_equal(valid, expected)
        assert valid.sum() == 4 * 5

    def test_regions_that_miss_the_map_leave_nothing_valid(self) -> None:
        band = Validity().narrow_regions([box(5000, 5000, 6000, 6000)])

        assert not band.pixels(self.MAP, self.SHAPE).any()

    def test_regions_and_a_raster_are_both_needed(self) -> None:
        band = (
            Validity()
            .narrow_regions([box(310, 110, 490, 290)])
            .narrow_raster(
                raster((30, 40), slice(None), slice(10, 25)),
                Placement(1, 0, 0, 400, 300, 2.0),
            )
        )

        valid = band.pixels(self.MAP, self.SHAPE)

        x0, y0 = 2 * self.CENTRE_X, 2 * self.CENTRE_Y
        in_regions = ((x0 > 310) & (x0 < 490))[None, :] & ((y0 > 110) & (y0 < 290))[
            :, None
        ]
        on_raster = np.broadcast_to(
            (self.CENTRE_X >= 100) & (self.CENTRE_X < 250), self.SHAPE
        )
        np.testing.assert_array_equal(valid, in_regions & on_raster)


class TestRealLevelSizes:
    # Level 4 of the slide is 95 x 71 pixels and level 1 is 1600 x 1200: along y
    # a raster pixel is 1200 / 71 = 16.9 level-1 pixels, not the 32 / 1.9 = 16.84
    # that the downsamples give.
    COARSE = Placement(4, 0, 0, 95, 71, 32.0, level_size=(95, 71))

    def window(self, y: int) -> Placement:
        return Placement(1, 0, y, 200, 200, 1.9, level_size=(1600, 1200))

    def test_the_levels_real_sizes_decide_which_rows_a_window_reads(self) -> None:
        # At y = 590 the window starts at row int(590 * 71 / 1200) = 34 and is
        # int(200 * 71 / 1200) = 11 rows tall: rows 34..45. By the downsample
        # ratio it would start at int(590 / 16.84) = 35.
        for row, passes in [(33, False), (34, True), (44, True), (45, False)]:
            pixels = np.zeros((71, 95), bool)
            pixels[row, :] = True
            band = Validity().narrow_raster(pixels, self.COARSE)

            assert band.passes(self.window(590)) is passes, row

    def test_without_the_sizes_the_downsample_ratio_maps_between_levels(self) -> None:
        pixels = np.zeros((71, 95), bool)
        pixels[34, :] = True
        band = Validity().narrow_raster(pixels, LEVEL_3_WHOLE)
        window = Placement(1, 0, 590, 200, 200, 1.9)

        # Level 3 is 142 rows at 16: 590 * 1.9 / 16 / 2 = row 35.
        assert not band.passes(window)

    def test_the_sizes_apply_to_the_pixels_of_a_map_too(self) -> None:
        pixels = np.zeros((71, 95), bool)
        pixels[34:46, :] = True
        band = Validity().narrow_raster(pixels, self.COARSE)
        cells = Placement(1, 0, 590, 200, 200, 1.9, level_size=(1600, 1200))

        valid = band.pixels(cells, (200, 200))

        # Row r of the map is level-1 y 590 + r + 0.5, in the raster at
        # (590 + r + 0.5) * 71 / 1200: raster rows 34..45 are y 574.6 to 777.5,
        # so rows 0..186 of the map are valid (590 + 186.5 < 777.46).
        assert valid[:187].all()
        assert not valid[187:].any()


class TestPixelsOfPartOfAMap:
    MAP = Placement(1, 100, 50, 200, 100, 2.0, 0.1)

    def test_rows_and_columns_give_the_slice_of_the_whole_answer(self) -> None:
        band = (
            Validity()
            .narrow_raster(
                raster((30, 40), slice(5, 25), slice(10, 25)),
                Placement(1, 0, 0, 400, 300, 2.0),
            )
            .narrow_regions([box(250, 120, 480, 280)])
        )

        whole = band.pixels(self.MAP, (5, 10))

        for rows, columns in [
            (slice(1, 4), slice(2, 9)),
            (slice(None), slice(3, 6)),
            (slice(2, 3), slice(None)),
            (slice(4, 99), slice(0, 99)),
            (slice(3, 3), slice(None)),
        ]:
            part = band.pixels(self.MAP, (5, 10), rows, columns)
            np.testing.assert_array_equal(part, whole[rows, columns])
            assert part.shape == whole[rows, columns].shape

    def test_the_finest_raster_pixel_is_the_smallest_along_each_axis(self) -> None:
        band = (
            Validity()
            .narrow_raster(np.ones((30, 40), bool), Placement(1, 0, 0, 400, 300, 2.0))
            .narrow_raster(np.ones((15, 80), bool), Placement(1, 0, 0, 400, 300, 2.0))
        )

        # 800 x 600 level-0 pixels over 40 x 30 and 80 x 15: 20 x 20 and 10 x 40.
        assert band.finest() == (10.0, 20.0)
        assert Validity().finest() is None
        assert Validity().narrow_regions([box(0, 0, 1, 1)]).finest() is None


def test_the_placement_of_a_map_follows_its_cells_not_the_level() -> None:
    padded = Placement(0, 10, 20, 1000, 700, 1.0, 0.25)

    over = padded.over(rows=200, columns=300)

    assert (over.width, over.height) == (1200, 800)
    assert (over.level, over.x, over.y, over.scale) == (0, 10, 20, 0.25)
