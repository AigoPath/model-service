"""What the kinds in a pipeline's chain declare: item counts, links, items and the run's artifacts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pytest

from components import (
    Gather,
    Grid,
    Items,
    Output,
    Placement,
    RunContext,
    Split,
    Value,
    slots,
)
from components.splits.tiles import Tiles
from components.steps.sigmoid import Sigmoid
from model_service.contracts.failures import InvalidInvocation
from model_service.formats import regions
from model_service.registry import default_registry
from tests.components.helpers import fake_slide


if TYPE_CHECKING:
    from pathlib import Path

    from components import Cut


def tiles(**options: Any) -> Tiles:
    built = Tiles.from_options({"tile_size": 64, "mpp": 0.5} | options)
    assert isinstance(built, Tiles)
    return built


SLIDE = Value("slide", "object", (), "one")
REGIONS = Value("regions", "object", (), "one")


def test_tiles_of_a_slide_take_the_slide_and_give_many_tiles_at_the_asked_resolution() -> (
    None
):
    contract = tiles().link(SLIDE)

    assert contract.takes == SLIDE
    assert contract.gives == Value("image", "uint8", (3, 64, 64), resolution=0.5)
    assert contract.gives.origin == "tile_size: 64"
    assert contract.refusal is None


def test_tiles_of_regions_take_regions() -> None:
    contract = tiles().link(REGIONS)

    assert contract.takes == REGIONS
    assert contract.gives == Value("image", "uint8", (3, 64, 64), resolution=0.5)


def test_tiles_of_a_scores_map_keep_its_channels() -> None:
    taken = Value("scores", "float32", (3, 120, 90), "one", resolution=0.5)

    contract = tiles(skip_background=False).link(taken)

    assert contract.takes.fits(taken)
    assert contract.gives.given(contract.takes, taken) == Value(
        "scores", "float32", (3, 64, 64), resolution=0.5
    )
    assert contract.refusal is None


def test_tiles_of_a_map_at_another_resolution_do_not_fit_it() -> None:
    taken = Value("image", "uint8", (3, 120, 90), "one", resolution=0.25)

    contract = tiles(skip_background=False).link(taken)

    assert not contract.takes.fits(taken)
    assert str(contract.takes) == "image uint8[3,?,?] (one item) at 0.5 mpp"


def test_tiles_of_a_map_refuse_to_skip_background() -> None:
    taken = Value("scores", "float32", (1, 120, 90), "one", resolution=0.5)

    refusal = tiles(skip_background=True).link(taken).refusal

    assert refusal is not None
    assert "skip_background" in refusal
    assert tiles(skip_background=True).link(SLIDE).refusal is None


def test_tiles_of_many_items_do_not_fit() -> None:
    taken = Value("slide", "object", (), "many")

    assert not tiles().link(taken).takes.fits(taken)


def test_a_value_of_another_type_gets_the_slide_contract_and_so_a_mismatch() -> None:
    taken = Value("embedding", "float32", (8,), "one")

    assert not tiles().link(taken).takes.fits(taken)


def test_tiles_name_what_they_read_from_the_run() -> None:
    assert tiles().inputs() == {"region_of_interest": False}
    assert tiles(region_of_interest="required").inputs() == {"region_of_interest": True}
    assert tiles(region_of_interest="ignored").inputs() == {}
    assert tiles().reads() == {"tissue"}
    assert tiles(skip_background=False).reads() == frozenset()


def test_a_step_takes_whatever_count_it_follows_and_gives_it_back() -> None:
    sigmoid = Sigmoid.from_options({})
    assert isinstance(sigmoid, Sigmoid)
    for count in ("one", "many"):
        incoming = Value("scores", "float32", (1, 4, 4), count)  # type: ignore[arg-type]

        contract = sigmoid.link(incoming)

        assert contract.takes.fits(incoming)
        assert contract.gives.count == count


def test_a_step_maps_items_keeping_their_keys_and_placements(tmp_path: Path) -> None:
    sigmoid = Sigmoid.from_options({})
    assert isinstance(sigmoid, Sigmoid)
    placements = tuple(Placement(0, i, 0, 4, 4, 1.0) for i in range(3))
    items = Items(
        ((0, 0), (0, 4), (0, 8)),
        np.zeros((3, 1, 4, 4), np.float32),
        placements,
        {"model_id": "m"},
    )
    with RunContext(tmp_path, {}) as run:
        mapped = sigmoid.map(items, run)

    assert mapped.keys == items.keys
    assert mapped.placements == placements
    assert mapped.meta == {"model_id": "m"}
    np.testing.assert_allclose(mapped.values, 0.5)


def test_items_need_one_key_and_placement_per_value() -> None:
    placement = Placement(0, 0, 0, 4, 4, 1.0)

    with pytest.raises(ValueError, match="one each per item"):
        Items(((0,),), np.zeros((2, 4)), (placement, placement))
    items = Items.one(np.zeros((1, 4)), placement)
    with pytest.raises(ValueError, match="one each per item"):
        items.with_values(np.zeros((2, 1, 4)))


def test_one_item_made_of_a_memory_map_stays_that_memory_map(tmp_path: Path) -> None:
    mapped = np.lib.format.open_memmap(
        tmp_path / "map.npy", mode="w+", dtype=np.float32, shape=(1, 8, 8)
    )

    items = Items.one(mapped, Placement(0, 0, 0, 8, 8, 1.0), key=(3,))

    assert items.keys == ((3,),)
    assert items.values.shape == (1, 1, 8, 8)
    assert isinstance(items.values, np.memmap)
    assert items.values.base is not None
    mapped[0, 0, 0] = 7
    assert items.values[0, 0, 0, 0] == 7


def test_positions_at_level_zero_are_derived_from_the_levels_integers() -> None:
    placement = Placement(1, 10, 20, 100, 50, 1.9)

    assert placement.origin_level0 == pytest.approx((19.0, 38.0))
    assert placement.extent_level0 == pytest.approx((190.0, 95.0))


def test_a_split_must_take_one_item_and_give_many() -> None:
    with pytest.raises(TypeError, match="is a split"):

        class Backwards(Split):
            name = "backwards"
            takes: ClassVar[Value] = Value("slide", "object", (), "many")
            gives: ClassVar[Value] = Value("image", "uint8", (3, 1, 1), "one")

            def cut(self, item: Items, value: Value, run: RunContext) -> Cut:  # type: ignore[override]
                raise NotImplementedError


def test_a_gather_must_take_many_items_and_give_one() -> None:
    with pytest.raises(TypeError, match="is a gather"):

        class Backwards(Gather):
            name = "backwards"
            takes: ClassVar[Value] = Value("scores", "float32", (1, 1, 1), "one")
            gives: ClassVar[Value] = Value("scores", "float32", (1, 1, 1), "many")

            def open(self, grid: Grid, value: Value, run: RunContext) -> None:
                raise NotImplementedError

            def add(self, items: Items) -> None:
                raise NotImplementedError

            def close(self) -> Items:
                raise NotImplementedError


def test_an_output_may_take_either_count() -> None:
    class Either(Output):
        name = "either"
        takes: ClassVar[Value] = Value("scores", "float32", (1, 1, 1), "one")
        gives: ClassVar[Value] = Value("scores", "float32", (1, 1, 1), "one")

        def open(self, destination: Any, value: Value, run: Any, grid: Any) -> None:
            raise NotImplementedError

        def add(self, items: Items) -> None:
            raise NotImplementedError

        def close(self) -> Path:
            raise NotImplementedError

    assert Either.takes.count == "one"


def test_the_steps_slot_takes_steps_splits_and_gathers_and_the_old_one_only_steps() -> (
    None
):
    registry = default_registry()

    assert registry.lookup(slots.STEPS, "tiles") is Tiles
    assert registry.lookup(slots.STEPS, "sigmoid") is Sigmoid
    assert registry.lookup(slots.MAP_STEPS, "tiles") is None
    assert registry.lookup(slots.MAP_STEPS, "sigmoid") is Sigmoid
    assert registry.lookup(slots.OUTPUTS, "tiles") is None
    assert slots.STEPS.noun == "step, split or gather"
    assert slots.SINKS.noun == "sink"


def test_the_run_opens_its_slide_only_when_asked(tmp_path: Path) -> None:
    with RunContext(tmp_path, {"slide": tmp_path / "missing.tiff"}) as run:
        assert run.regions() is None
        with pytest.raises(InvalidInvocation, match="not a readable slide"):
            run.slide()


def test_the_run_hands_out_one_slide_and_one_tissue_mask(tmp_path: Path) -> None:
    with RunContext(tmp_path, {"slide": fake_slide(tmp_path / "s.tiff")}) as run:
        assert run.slide() is run.slide()
        first = run.tissue()
        assert run.tissue() is first
        assert 0 < first.fraction < 1
        item = run.slide_item()
        assert item.keys == ((),)
        assert item.values[0] is run.slide()
        assert item.placements == (Placement(0, 0, 0, 256, 256, 1.0),)


def test_a_slide_too_uniform_for_tissue_detection_is_the_callers_error(
    tmp_path: Path,
) -> None:
    flat = fake_slide(tmp_path / "flat.tiff", np.full((256, 256, 3), 240, np.uint8))

    with (
        RunContext(tmp_path, {"slide": flat}) as run,
        pytest.raises(InvalidInvocation, match="too uniform"),
    ):
        run.tissue()


def test_the_run_reads_the_region_of_interest_once(tmp_path: Path) -> None:
    from shapely import box

    path = tmp_path / "roi.geojson"
    regions.write(path, (regions.Region("a", box(0, 0, 10, 10)),))

    with RunContext(
        tmp_path, {"slide": tmp_path / "s", "region_of_interest": path}
    ) as run:
        found = run.regions()
        assert found is not None
        assert [r.id for r in found] == ["a"]
        assert run.regions() is found


def test_a_malformed_region_of_interest_is_the_callers_error(tmp_path: Path) -> None:
    path = tmp_path / "roi.geojson"
    path.write_text("not json")

    with (
        RunContext(
            tmp_path, {"slide": tmp_path / "s", "region_of_interest": path}
        ) as run,
        pytest.raises(InvalidInvocation, match="region_of_interest"),
    ):
        run.regions()
