# Write a component

Catalog files name components with `{use: <name>, …}`. When the piece you
need doesn't exist, write it as one small class in one file, with one test.
You don't touch the catalog loader, the host or the runner: a folder scan
finds the new class, checks its declaration and lists it in the reference
docs.

## Pick the kind and the folder

Everything you write lives in `src/components/`. The kind decides where a
catalog file may name the component, and its folder there must match it:

| You need | Kind | Folder in `src/components/` |
| --- | --- | --- |
| Weights from somewhere new | loader | `loaders/` |
| A new way to run weights | runtime | `runtimes/` |
| A per-tile transform, in a model's `pre:`/`post:` or as a pipeline step | step | `steps/` |
| A new way to cut one item into many (tiles of a slide, of regions, of a map) | split | `splits/` |
| A new way to collect many items into one (stitch, stack) | gather | `gathers/` |
| A new file format for a pipeline's final value | value type | a module in `src/model_service/value_types/` and one in `src/model_service/formats/` (see [How a final value becomes a file](#how-a-final-value-becomes-a-file)) |
| A new EMPAIA input or output type | converter, publisher | `providers/empaia/converters/`, `providers/empaia/publishers/` |

Each kind's base class in `src/components/_kinds/` names both: its `slots`
and its `folder`. A component in the wrong folder fails the scan with an
error naming the folder it belongs in.

Start from your kind's template in
[src/components/_templates/](../../src/components/_templates/):
[loader](../../src/components/_templates/loader.py),
[runtime](../../src/components/_templates/runtime.py),
[step](../../src/components/_templates/step.py),
[split](../../src/components/_templates/split.py),
[gather](../../src/components/_templates/gather.py),
[converter](../../src/components/_templates/converter.py) or
[publisher](../../src/components/_templates/publisher.py). Copy it into the
folder, then replace `my_component`, `MyComponent` and the `<placeholders>`.
Each template passes its kind's conformance suite as copied
(`tests/components/test_templates.py` checks that), so the suite's first
failure points at your change. The scan skips `_templates/`, so the
templates never show up as components.

Each kind's base class in `src/components/_kinds/` (`step.py`, `gather.py`, ...)
documents the methods to write, and [Components](../reference/components.md) links
the code of every existing component, often the closest example.
The EMPAIA types a converter or publisher works with (the job gateway, its
errors, primitive types) are in `src/components/_kinds/empaia.py`.

## Write it

Say you want a mask, not a score map: every score at or above a cutoff
becomes 1, the rest 0. A step in the model's `post:` does that.
`src/components/steps/threshold.py`:

```python
"""The `threshold` step: scores at or above a cutoff become 1, the rest 0."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from pydantic import Field

from components import Options, Step, Value


class ThresholdOptions(Options):
    """Options of the `threshold` step."""

    at: float = Field(0.5, description="The cutoff; scores at or above it become 1.")


class Threshold(Step):
    """Turns scores into a 0/1 mask at a cutoff.

    `post: [{use: threshold, at: 0.65}]` after a model that returns
    probabilities gives 1 where the score reaches 0.65.
    """

    name = "threshold"
    Options = ThresholdOptions
    example_options: ClassVar[dict[str, Any]] = {"at": 0.5}
    takes: ClassVar[Value] = Value(None, "float32", None)
    gives: ClassVar[Value] = Value(None, "float32", None)
    options: ThresholdOptions

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Compare every score with the cutoff.

        Args:
            values: Scores of any shape, one per item.

        Returns:
            0 or 1 per score, in the same shape.
        """
        return (values >= self.options.at).astype(np.float32)
```

The shared steps in `src/components/steps/` are real examples of the same
shape: `normalize.py`, `resize.py` and `center_crop.py` prepare tiles, and
`cls_mean_pool.py` reduces a transformer's tokens to embeddings.

What each part is for:

- `name` is what catalog files write after `use:`. Two components of one
  kind can't share a name.
- `Options` lists what a file may set. Unknown keys are errors, and every
  field needs a `description`, which becomes the option's line in the
  reference docs and the editor's hover text. An option a pipeline file may
  tie to one of its parameters needs nothing more: a scalar option (boolean,
  number, string or enumeration) accepts `{parameter: <name>}`, and the
  parameter takes its type, bounds and description from your field.
- `takes` and `gives` declare the value, as a `Value(type, dtype, shape,
  count, resolution)`: the name of a value type (`image`, `scores`,
  `embedding`, ...; `None` for any, which `gives` turns into the type taken),
  the dtype, the shape without the batch axis, `many` items (the default; `one`
  is a single item) and a resolution in microns per pixel if known (`None`
  is unknown, and `gives` then keeps the one taken). A size is a number, `None` for any size, the name of one of your
  options, or a name that `takes` binds and `gives` reuses (`normalize`
  takes `image uint8[3,height,width]` and gives `float32[3,height,width]`). A
  shape of `None` is any rank; in `gives` it keeps the shape taken. The
  catalog check uses them to tell a file author that your step doesn't fit
  before anything runs. A step sees only the values, never the tile
  positions; those ride beside each item as its placement, which splits and
  gathers set and read.
- A step that needs more than the values (where its items sit, the run's
  slide, or the band) derives from `MapStep` and writes `map(items, run)`
  instead of `__call__`. It can only be a pipeline step: the loader refuses
  it in a model's `pre:` or `post:`, whose steps see bare arrays. `read_level`
  and `score_threshold` are examples. A step that changes the band sets
  `narrows = True` (see [Narrowing the band](#narrowing-the-band)); any other
  step gives on the band it was given, and the conformance suite checks it.
- The class docstring is the component's reference page.
- Import heavy libraries (torch, ONNX Runtime, OpenSlide) inside methods,
  never at the top of the module. The control plane imports every component to check
  catalog files and must stay free of them.
- A step that reduces what the runtime gives (pooling tokens, dropping
  register tokens) may override `unreduced(output)`, which says what a raw caller who
  asks for the unreduced reply gets left of one item's runtime output;
  `cls_mean_pool` drops its register tokens. The default keeps everything.
- Override `hint()` if you can tell a file author which value to change when
  a check fails; `huggingface.py` does it for a bad `revision`.

## Splits and gathers

A pipeline is one chain through which a value flows, and three kinds change
how many items there are: a split takes one item and gives many, a gather takes
many and gives one, a step (a map) keeps the count. They share what a step
declares (`takes`, `gives`, `link()`), and each fixes its own count (`counts`
on the kind): a class that declares a split taking many fails when it is
created, and a step takes whatever count it follows. A split whose input decides what it does, as `tiles`
does for a slide or a map, overrides `link(incoming)`, which returns
the `Contract` (what it takes and gives, and a `refusal` when it cannot work on
the value) for the value before it.

Items are `Items`: keys, data and `Placement`s, plus typed fields for what
some values carry beside their data (`scored`, `producer`, `rows`, below). A
`Placement` is a window of a slide level in that level's pixels, with the
level's downsample, its whole size (`level_size`) and its microns per pixel
(`level_mpp`), and the data's `scale` (data pixels per level pixel).
`run.level_placement(level)` gives the placement of a whole level, so a split
or a narrowing step never reads those numbers off the slide itself.

A split describes how it cut as a `Grid`: the `source` placement of what it
cut (the whole level for a slide, the map's own placement for a map), the
extent of the item's data, and the tile size and stride in the item's pixels.
`grid.tile(key)` is the placement of the tile at a key and
`grid.placement(scale)` the placement of what a gather makes from the tiles,
over the source. A component reads the run through `RunContext`: the lazy
`slide()` and the `regions()` of interest; it declares what it reads in
`inputs()` (extra run inputs, with whether each is required).

Every `Items` also carries a `validity`: a `Validity` band of the places where
the data means anything, everywhere by default. `passes(placement,
min_fraction)` says whether a tile window is valid enough, and
`pixels(placement, shape)` which pixels of a map are valid; a component never
re-implements that geometry. A band only narrows (`narrow_raster`,
`narrow_regions`). A split gives each tile `item.validity`, a step that builds
new `Items` passes its input's band on (the default `map` does), the runner
puts a model's band back (a replica never sees it) and a gather's result gets
the band of the item that was cut.

- A split's `cut(item, value, run)` is a context manager giving a `Cut`: the
  grid, every key in order, and `load(keys)`, which drops the positions
  `item.validity.passes(grid.tile(key))` rules out (skipped keys still count
  toward progress). The split template shows it.
- A gather's `open(grid, value, run)`, `add(items)` and `close()` collect into
  one item whose data may be a memory-mapped file; `release()` removes the
  file once the next stage has read it, and `abort()` is called instead of
  `close` when the run fails. A gather that ends the pipeline makes its output:
  the runner writes the result in its value type's format.
- A split whose options fix its tiles says so in `spacing()` (tile edge and
  stride in pixels), and a gather that cannot put back every spacing refuses
  one in `check_spacing(spacing, value)` with a `Problem`; the catalog reports
  it at the split when the pipeline loads. `stitch` refuses a stride that
  would split each score pixel into more than 16 cells along an axis.
- A gather places its result with `grid.placement(scale)` and leaves on it
  what its value type's writer needs: `stitch` the `scored` mask (which cells
  any tile covered); `stack` the `producer` (the model's ID and summary names)
  and the `Rows` (the grid and each row's tile corner). A model step names
  itself as the `producer` of the items it gives and keeps the rest, so a
  stitched map run through a model that keeps its cells still has its
  `scored` mask. The runner gives a gather one empty batch naming the
  producer when no tile was kept, because an empty table still has a header.

### How a final value becomes a file

A pipeline's `output:` is the value its last step gives: one item whose value
type has a data format. The loader refuses anything else, and the error tells
the author to end the steps with a gather such as `stitch` or `stack`. The
value type writes its own items: `ValueType.write(path, item)` takes one item
of the type with the fields above and writes the type's data format
(`file_format()` names it, with its extension and media type); a type without
a file format (`slide`, `image`, `embedding`) refuses. The code is the `write`
function of the type's module in `src/model_service/value_types/`, next to the
format's own reader and writer in `formats/`, so a new type with a format is
one module and the runner stays unchanged. The runner writes the final item
into a staging directory next to the destination and moves it into place only
when the whole run succeeded, then releases the gather's temporary file. To
make a new kind of file, write a gather that gives a value of the new type.

The shared components and what they take:

| Component | Kind | Takes, gives |
| --- | --- | --- |
| `tiles` | split | the slide or a map to tiles, where the validity band lets them through; `min_valid_fraction` is the share of each mask a tile needs |
| `stitch` | gather | score maps to one map; optional `mpp` pools each tile's map to a coarser resolution |
| `stack` | gather | embeddings to a table, in key order |
| `read_level` | step | the slide to one image at an `mpp` |
| `tissue_otsu` | step | the slide, with its band narrowed to the tissue multi-Otsu finds |
| `mask_input` | step | the slide, with its band narrowed to the run input `tissue_mask` |
| `roi` | step | the slide, with its band narrowed to the run's `region_of_interest`; `required` says whether the run must give it |
| `score_threshold` | step | one stitched map to the slide, narrowed to where the map reaches a threshold (and the map's own band) |

### Narrowing the band

A component that limits where later work runs is an ordinary map step from the
slide to the slide that returns its input with a narrower band, so adding a
way to make masks changes neither the runner nor the loader. Derive from
`SlideNarrowing` (`components/steps/_narrowing.py`, a `MapStep` with
`narrows = True`) and write `narrowed(band, run)`, which returns
`band.narrow_raster(pixels, placement)` or `band.narrow_regions(polygons)`.
Place a raster over the level it was made on with
`run.level_placement(level)`: a window on another level maps through the two
levels' real sizes. A step reads the flowing value and
the run's inputs and never an earlier step's output; the band is the only side
channel, and it only narrows. A mask that arrives as a run input declares it in
`inputs()` (`mask_input` does).

## Test it

`tests/components/test_conformance.py` runs your kind's conformance suite on
every registered component, so yours is covered as soon as the file exists.
It checks the docstring, the option descriptions, `example_options` and the
declared dimensions, then runs the component the way its kind is used:

- a step keeps every item, gives the value it declares, and gives on the band
  it was given unless it sets `narrows`;
- a split cuts an item into distinct keys in order under the item's key, and
  loads items that fit what it gives; a gather collects an empty batch and
  some batches into one item that fits what it gives, and aborts cleanly;
- a loader fetches a local weights file to a path that exists, and its
  `revision()` is a non-empty string that matches `expected_revision()`;
- a runtime loads tiny weights into a function that keeps the batch length;
- a converter's `io_fragment` has a string `type`, and `materialize` reads
  a fake EMPAIA job (`FakeGateway`) into a file in its directory without
  writing to the job;
- a publisher's `io_fragment` has a `type` it emits, `prepare` on a sample
  file of its format writes nothing, and the commit it returns writes.

A loader or a runtime needs an entry, keyed by its name, in
`tests/components/helpers/offline.py`: for a loader, options that fetch a
given local file without a network (`local` points `path` at it, `mlflow`
gives a `file://` URI); for a runtime, a function that writes tiny weights
it loads and a batch for them (`onnx` gets a two-node graph, `timm` timm's
`test_vit`, `constant` an empty file). Without one, the suite checks only
the declaration and the test is skipped with the component's name.

A converter for a new EAD type adds example input data to
`EXAMPLE_INPUTS`, and a publisher of a new format adds a sample writer to
`SAMPLES`, both in `tests/components/helpers/empaia.py`.

Add a test of what your component computes. `tests.components.helpers` runs
a component the way the runner would, without Ray or a cluster:

```python
import numpy as np

from components.steps.threshold import Threshold
from tests.components.helpers import run_component


def test_threshold_keeps_scores_at_or_above_the_cutoff() -> None:
    scores = np.array([[0.2, 0.5, 0.9]], dtype=np.float32)

    out = run_component(Threshold, scores, options={"at": 0.5})

    np.testing.assert_array_equal(out, [[0.0, 1.0, 1.0]])
```

The other helpers cover the rest of the kinds:

- `run_split(MySplit.from_options(options), {"slide": path})` cuts the run's
  slide (or an item you pass) and returns the grid, every key and the items
  loaded, from `tests.components.helpers.splitting`.
- `FakeHandle(compute)` stands in for a served model whose output is
  `compute(tile)`; `positional_slide(path)` writes a slide whose pixels spell
  their own position, so a test can tell where each tile came from.

Regenerate the reference docs so they list your component, then run the
whole suite:

```sh
PYTHONPATH=src uv run tools/generate.py
uv run pytest
```

Run `uv run pytest` before every deploy. The catalog check, the conformance
suite and your own test are what keep a broken component or catalog file
off the cluster; Helm refuses only a few cases when it renders, and nothing
else checks the file before a replica imports it.

## Use it

Name it in a catalog file and check that file:
`post: [{use: threshold}]` in a model, then `uv run pytest tests/catalog`.
A component is code, so deploying it needs a new image; catalog files that
use it deploy with `helm upgrade` once the image runs.
