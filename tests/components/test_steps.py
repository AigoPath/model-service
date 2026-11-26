"""What the shared steps compute, against fixed values.

`normalize`, `resize` and `center_crop` are checked against torchvision's
results for one small tile, stored in `data/step_references.npz` (made by
`data/make_step_references.py`), so the check runs without torchvision.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from components.steps.center_crop import CenterCrop
from components.steps.normalize import Normalize
from components.steps.onnx_head import OnnxHead
from components.steps.resize import Resize
from tests.components.helpers import run_component
from tests.support import onnx_graphs


REFERENCES = np.load(Path(__file__).parent / "data" / "step_references.npz")
TILE = REFERENCES["tile"][None]


def test_normalize_matches_torchvision_to_tensor_and_normalize() -> None:
    out = run_component(Normalize, {"tile": TILE}, options={"preset": "imagenet"})

    assert out["tile"].dtype == np.float32
    np.testing.assert_array_equal(out["tile"][0], REFERENCES["normalize_imagenet"])


@pytest.mark.parametrize("interpolation", ["bilinear", "bicubic", "nearest"])
@pytest.mark.parametrize("size", [5, 12])
def test_resize_matches_torchvision(interpolation: str, size: int) -> None:
    options = {"size": size, "interpolation": interpolation}

    out = run_component(Resize, {"tile": TILE}, options=options)

    expected = REFERENCES[f"resize_{interpolation}_{size}"]
    np.testing.assert_array_equal(out["tile"][0], expected)


@pytest.mark.parametrize("size", [4, 9, 12])
def test_center_crop_matches_torchvision(size: int) -> None:
    out = run_component(CenterCrop, {"tile": TILE}, options={"size": size})

    np.testing.assert_array_equal(out["tile"][0], REFERENCES[f"center_crop_{size}"])


def test_onnx_head_scores_the_flattened_features(tmp_path: Path) -> None:
    weight = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=np.float32)
    graph = onnx_graphs.linear_head(tmp_path / "head.onnx", weight, np.zeros(2))
    features = np.array([[[0, 0], [0, 0]], [[2, 0], [1, 0]]], dtype=np.float32)

    out = run_component(
        OnnxHead, {"features": features}, options={"channels": 2}, weights=graph
    )

    # Row 1 flattens to [2, 0, 1, 0]: logits [3, 0].
    expected = np.array([[0.5, 0.5], [1, np.exp(-3)] / (1 + np.exp(-3))])
    assert out["scores"].shape == (2, 2, 1, 1)
    np.testing.assert_allclose(out["scores"][:, :, 0, 0], expected, rtol=1e-6)


def test_onnx_head_refuses_a_graph_with_other_channels(tmp_path: Path) -> None:
    graph = onnx_graphs.linear_head(
        tmp_path / "head.onnx", np.ones((2, 3), dtype=np.float32), np.zeros(3)
    )

    with pytest.raises(ValueError, match="`channels` is 2"):
        run_component(
            OnnxHead,
            {"features": np.ones((1, 2), dtype=np.float32)},
            options={"channels": 2},
            weights=graph,
        )
