"""The `onnx_head` step: a small ONNX graph over a model's embeddings."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import Field

from components import Col, Options, Step


if TYPE_CHECKING:
    from pathlib import Path

    from components import Batch


class OnnxHeadOptions(Options):
    """Options of the `onnx_head` step.

    Attributes:
        channels: Scores the graph gives per row.
        threads: ONNX Runtime's intra-op threads.
    """

    channels: int = Field(
        ge=1, description="Scores the graph gives per row, e.g. one per class."
    )
    threads: int = Field(1, ge=1, description="ONNX Runtime's intra-op threads.")


class OnnxHead(Step):
    """Scores each row's `features` with a small ONNX graph on CPU, e.g. a linear head.

    ```yaml
    steps:
      - {model: virchow2}
      - {use: onnx_head, channels: 7, loader: {use: mlflow, uri: "…/head.onnx"}}
    ```

    The graph takes the row's features flattened to one float32 vector, as
    `(rows, features)`, and returns `(rows, channels)`; Virchow2's two
    summaries become one vector of 2560. End the graph in a sigmoid or
    softmax: the scores go into the heatmap as they are. It runs in the
    pipeline runner after the model step, so the embeddings travel once and
    every head shares the encoder.
    """

    name = "onnx_head"
    Options = OnnxHeadOptions
    loads_weights = True
    example_options: ClassVar[dict[str, Any]] = {"channels": 2}
    reads: ClassVar[dict[str, Col]] = {"features": Col("float32", None)}
    adds: ClassVar[dict[str, Col]] = {"scores": Col("float32", ("channels", 1, 1))}
    options: OnnxHeadOptions

    def load(self, weights: Path) -> None:
        """Open the graph on ONNX Runtime's CPU provider.

        Args:
            weights: The ONNX file, or a folder holding exactly one.

        Raises:
            ValueError: If a folder holds no ONNX file or several.
        """
        import onnxruntime as ort

        if weights.is_dir():
            graphs = sorted(weights.rglob("*.onnx"))
            if len(graphs) != 1:
                raise ValueError(
                    f"{weights} holds {len(graphs)} ONNX files; give the head's file"
                )
            weights = graphs[0]
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.options.threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(weights), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name

    def __call__(self, batch: Batch) -> Batch:
        """Add each row's scores.

        Args:
            batch: `features`, any shape per row.

        Returns:
            The batch with `scores` as `(rows, channels, 1, 1)`.

        Raises:
            RuntimeError: Before `load`.
            ValueError: If the graph gives another number of scores.
        """
        import numpy as np

        session = getattr(self, "_session", None)
        if session is None:
            raise RuntimeError("onnx_head ran before its weights were loaded")
        features = batch["features"]
        flat = features.reshape(len(features), -1).astype(np.float32, copy=False)
        (scores,) = session.run(None, {self._input: flat})
        channels = self.options.channels
        if scores.shape != (len(features), channels):
            raise ValueError(
                f"the head gave {scores.shape} scores for {len(features)} rows; "
                f"`channels` is {channels}"
            )
        return batch | {
            "scores": scores.astype(np.float32, copy=False).reshape(-1, channels, 1, 1)
        }
