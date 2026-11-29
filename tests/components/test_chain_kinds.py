"""What the kinds in a pipeline's chain declare: item counts, links, items and the run's artifacts."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pytest

from components import (
    Gather,
    Grid,
    Items,
    Placement,
    Producer,
    RunContext,
    Split,
    Step,
    Value,
    slots,
)
from components.gathers.stitch import Stitch
from components.splits.tiles import Tiles
from components.steps.score_threshold import ScoreThreshold
from components.steps.sigmoid import Sigmoid
from model_service.contracts.failures import InvalidInvocation
from model_service.formats import regions
from model_service.registry import default_registry
from tests.components.helpers import fake_slide


if TYPE_CHECKING:
    from pathlib import Path

    from components import Cut


# Level 0 of a 256 x 256 slide at 0.5 µm/px.
LEVEL = Placement(0, 0, 0, 256, 256, 1.0, (256, 256), (0.5, 0.5))


def tiles(**options: Any) -> Tiles:
    built = Tiles.from_options({"tile_size": 64, "mpp": 0.5} | options)
    assert isinstance(built, Tiles)
    return built


SLIDE = Value("slide", "object", (), "one")


def test_tiles_of_a_slide_take_the_slide_and_give_many_tiles_at_the_asked_resolution() -> (
    None
):
    contract = tiles().link(SLIDE)

    assert contract.takes == SLIDE
    assert contract.gives == Value("image", "uint8", (3, 64, 64), resolution=0.5)
    assert contract.gives.origin == "tile_size: 64"
    assert contract.refusal is None


def test_tiles_of_a_scores_map_keep_its_channels() -> None:
    taken = Value("scores", "float32", (3, 120, 90), "one", resolution=0.5)

    contract = tiles().link(taken)

    assert contract.takes.fits(taken)
    assert contract.gives.given(contract.takes, taken) == Value(
        "scores", "float32", (3, 64, 64), resolution=0.5
    )
    assert contract.refusal is None


def test_tiles_of_a_map_at_another_resolution_do_not_fit_it() -> None:
    taken = Value("image", "uint8", (3, 120, 90), "one", resolution=0.25)

    contract = tiles().link(taken)

    assert not contract.takes.fits(taken)
    assert str(contract.takes) == "image uint8[3,?,?] (one item) at 0.5 mpp"


def test_tiles_of_many_items_do_not_fit() -> None:
    taken = Value("slide", "object", (), "many")

    assert not tiles().link(taken).takes.fits(taken)


def test_a_value_of_a_type_tiles_cannot_cut_is_refused_by_name() -> None:
    taken = Value("embedding", "float32", (8,), "one")

    assert tiles().link(taken).refusal == (
        "it cuts the slide, an image map or a scores map, not embedding "
        "float32[8] (one item)"
    )


def test_tiles_read_nothing_from_the_run_beside_the_slide() -> None:
    assert tiles().inputs() == {}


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
    placements = tuple(replace(LEVEL, x=i, width=4, height=4) for i in range(3))
    items = Items(
        ((0, 0), (0, 4), (0, 8)),
        np.zeros((3, 1, 4, 4), np.float32),
        placements,
        producer=Producer("m", ()),
    )
    with RunContext(tmp_path, {}) as run:
        mapped = sigmoid.map(items, run)

    assert mapped.keys == items.keys
    assert mapped.placements == placements
    assert mapped.producer == Producer("m", ())
    np.testing.assert_allclose(mapped.values, 0.5)


def test_items_need_one_key_and_placement_per_value() -> None:
    placement = replace(LEVEL, width=4, height=4)

    with pytest.raises(ValueError, match="one each per item"):
        Items(((0,),), np.zeros((2, 4)), (placement, placement))
    items = Items.one(np.zeros((1, 4)), placement)
    with pytest.raises(ValueError, match="one each per item"):
        items.with_values(np.zeros((2, 1, 4)))


def test_one_item_made_of_a_memory_map_stays_that_memory_map(tmp_path: Path) -> None:
    mapped = np.lib.format.open_memmap(
        tmp_path / "map.npy", mode="w+", dtype=np.float32, shape=(1, 8, 8)
    )

    items = Items.one(mapped, replace(LEVEL, width=8, height=8), key=(3,))

    assert items.keys == ((3,),)
    assert items.values.shape == (1, 1, 8, 8)
    assert isinstance(items.values, np.memmap)
    assert items.values.base is not None
    mapped[0, 0, 0] = 7
    assert items.values[0, 0, 0, 0] == 7


def test_the_origin_at_level_zero_is_derived_from_the_levels_integers() -> None:
    placement = Placement(1, 10, 20, 100, 50, 1.9, (1600, 1200), (0.475, 0.475))

    assert placement.origin_level0 == pytest.approx((19.0, 38.0))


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


def test_a_step_on_arrays_must_define_call() -> None:
    with pytest.raises(TypeError, match=r"define `__call__\(values\)`.*`MapStep`"):

        class NoCall(Step):
            name = "no_call"
            takes: ClassVar[Value] = Value("scores", "float32", (1, 1, 1))
            gives: ClassVar[Value] = Value("scores", "float32", (1, 1, 1))


def test_a_map_step_is_named_only_in_a_pipelines_steps() -> None:
    registry = default_registry()

    assert registry.lookup(slots.STEPS, "score_threshold") is ScoreThreshold
    assert registry.lookup(slots.POST, "score_threshold") is None
    assert registry.lookup(slots.PRE, "tissue_otsu") is None
    assert registry.lookup(slots.POST, "sigmoid") is Sigmoid


def test_the_steps_slot_takes_steps_splits_and_gathers() -> None:
    registry = default_registry()

    assert registry.lookup(slots.STEPS, "tiles") is Tiles
    assert registry.lookup(slots.STEPS, "stitch") is Stitch
    assert registry.lookup(slots.STEPS, "sigmoid") is Sigmoid
    assert registry.lookup(slots.STEPS, "write") is None
    assert slots.STEPS.noun == "step, split or gather"


def test_the_run_opens_its_slide_only_when_asked(tmp_path: Path) -> None:
    with RunContext(tmp_path, {"slide": tmp_path / "missing.tiff"}) as run:
        assert run.regions() is None
        with pytest.raises(InvalidInvocation, match="not a readable slide"):
            run.slide()


def test_the_run_hands_out_one_slide(tmp_path: Path) -> None:
    with RunContext(tmp_path, {"slide": fake_slide(tmp_path / "s.tiff")}) as run:
        assert run.slide() is run.slide()
        item = run.slide_item()
        assert item.keys == ((),)
        assert item.values[0] is run.slide()
        assert item.placements == (
            Placement(0, 0, 0, 256, 256, 1.0, (256, 256), (0.5, 0.5)),
        )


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
