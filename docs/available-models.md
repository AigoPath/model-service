# Raw inference

Every model answers single tiles on its own Ray Serve route,
`POST /<model-id>/` on the Ray Serve origin (`http://<release>-serve-svc:8000`
inside the cluster). The control plane doesn't proxy these calls; use a
[pipeline](reference/pipelines.md) to run a model over a whole slide. Which
models a deployment serves is in `GET /v1/models` on the control plane, and
[Models](reference/models.md) lists the ones in `catalog/`.

## Request and reply

Every model takes one LZ4 frame of its input's bytes in the declared
`input.dtype` and `input.shape` (C order, an image channels first), with that
shape in `x-input-shape` (e.g. `3,512,512`), and answers with one LZ4 frame of
its float32 output as `application/octet-stream`, with the output's shape in
`x-output-shape` (e.g. `1,1,1`). `GET /v1/models/<id>` returns the declaration
under `declaration.input` and `declaration.output`.

A missing or malformed `x-input-shape` is a 400. A shape that differs from the
declared one, or a body that is not one frame of exactly that input, is a 422.
Both answer the control plane's error body,
`{"detail": {"code": "invalid_request", "message": "...", "retryable": false}}`.
An output that breaks the declaration (wrong shape, NaN, a score outside the
declared `range`) fails the request with a plain 500. An unknown model ID is
Ray Serve's own plain-text 404.

## What a replica runs

`GET /<model-id>/describe` on the same origin answers what a replica loaded:

```json
{
  "id": "prostate-classifier-1",
  "digest": "5f0c…",
  "weights_revision": "mlflow-artifacts:/65/…/artifacts/model.onnx@sha256:9a1e…",
  "execution_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"]
}
```

`execution_providers` lists the providers ONNX Runtime actually uses, so a
model declared with `tensorrt: true` that lost TensorRT shows it here (and
the replica logs a warning when it starts). Replicas also log this line when
they are built. The call wakes a model scaled to zero, like any request.

## Example

```python
import httpx
import lz4.frame
import numpy as np

tile = np.zeros((3, 224, 224), dtype=np.uint8)  # virchow2 takes 224 px tiles
response = httpx.post(
    "http://model-service-serve-svc:8000/virchow2/",
    content=lz4.frame.compress(tile.tobytes()),
    headers={"x-input-shape": ",".join(map(str, tile.shape))},
    timeout=600,
)
response.raise_for_status()
shape = tuple(int(size) for size in response.headers["x-output-shape"].split(","))
features = np.frombuffer(lz4.frame.decompress(response.content), np.float32).reshape(shape)
print(features.shape)  # (2, 1280): the class token and the patch mean
```

The first request to a model scaled to zero waits for a GPU worker, which
can take a few minutes. `tools/warm_model.py` sends one blank tile to warm
a model. Concurrent requests to a batching model can differ slightly from a
request run alone (Virchow2: up to about 0.1%), because Ray batches them
together.
