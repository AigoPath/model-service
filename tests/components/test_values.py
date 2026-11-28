"""`Value`: which declarations satisfy which, and what a step gives."""

from __future__ import annotations

import pytest

from components import Value


IMAGE = Value("image", "uint8", (3, 8, 8))


@pytest.mark.parametrize(
    ("takes", "offered", "fits"),
    [
        (IMAGE, IMAGE, True),
        (IMAGE, Value("image", "uint8", (3, None, 8)), True),
        (IMAGE, Value("image", "float32", (3, 8, 8)), False),
        (IMAGE, Value("scores", "uint8", (3, 8, 8)), False),
        (IMAGE, Value(None, "uint8", (3, 8, 8)), True),
        (Value(None, "uint8", (3, 8, 8)), IMAGE, True),
        (IMAGE, Value("image", "uint8", (3, 8, 9)), False),
        (IMAGE, Value("image", "uint8", (3, 8)), False),
        (IMAGE, Value("image", "uint8", None), True),
        (IMAGE, Value("image", "uint8", (3, 8, 8), "one"), False),
        (
            Value("image", "uint8", (3, 8, 8), resolution=0.5),
            Value("image", "uint8", (3, 8, 8), resolution=0.5),
            True,
        ),
        (
            Value("image", "uint8", (3, 8, 8), resolution=0.5),
            Value("image", "uint8", (3, 8, 8), resolution=1.0),
            False,
        ),
        (Value("image", "uint8", (3, 8, 8), resolution=0.5), IMAGE, True),
        (IMAGE, Value("image", "uint8", (3, 8, 8), resolution=0.5), True),
    ],
)
def test_a_value_fits_when_type_dtype_count_shape_and_known_resolution_agree(
    takes: Value, offered: Value, fits: bool
) -> None:
    assert takes.fits(offered) is fits


def test_a_value_renders_what_a_mismatch_message_needs() -> None:
    assert str(Value("scores", "float32", (1, None, 4))) == "scores float32[1,?,4]"
    assert str(Value(None, "float32", None)) == "float32[...]"
    assert (
        str(Value("table", "float32", (2,), "one", 0.5))
        == "table float32[2] (one item) at 0.5 mpp"
    )


def test_a_step_that_names_nothing_keeps_the_type_and_resolution_it_took() -> None:
    taken = Value("scores", "float32", (1, 4, 4), resolution=2.0, origin="model m")
    step_takes = Value(None, "float32", None)

    given = Value(None, "float32", None).given(step_takes, taken)

    assert given == taken
    assert given.origin == "model m"


def test_a_step_that_names_a_type_or_resolution_overrides_what_it_took() -> None:
    taken = Value("scores", "float32", (1, 4, 4), resolution=2.0)

    given = Value("embedding", "float32", (8,), resolution=1.0).given(taken, taken)

    assert given == Value("embedding", "float32", (8,), resolution=1.0)


def test_named_sizes_are_bound_from_the_value_taken_and_the_rest_carries_over() -> None:
    takes = Value("image", "uint8", (3, "h", "w"))
    taken = Value("image", "uint8", (3, 5, 6), resolution=0.5, origin="tiles")

    given = Value("image", "float32", (3, "h", "w")).given(takes, taken)

    assert given == Value("image", "float32", (3, 5, 6), resolution=0.5)
    assert given.origin == "tiles"


def test_a_step_gives_the_count_it_declares() -> None:
    taken = Value("scores", "float32", (1, 1, 1))

    given = Value("scores", "float32", (1, 1, 1), "one").given(taken, taken)

    assert given.count == "one"
