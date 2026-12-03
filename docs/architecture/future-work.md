# Future work

What was written off for now, and how it could come back.

## Per-region measurement

One use case wanted a number for each region a user draws. Tumor purity is the
example: the share of epithelium over the valid tissue pixels of each region,
read off the segmenter's per-pixel scores. A `tumor-purity` pipeline and a
`region_fraction` output did this, and were removed. Nothing tested the
measurement end to end against a real slide, and it could not share a pipeline
with the heatmap it was measured on: a pipeline has one output (the file the
last step gives), and EMPAIA cannot post a collection of floats yet.

The same goes for a measure plus a map in one EMPAIA app. The case browser
would show the heatmap while the per-region numbers went to the public API.
With one output per pipeline that is two pipelines, and the app publishes one.

## How it could come back

- An item transform that gives `region_values`: a value type with one number, or none, per
  region, written in its own data format (`region_values` v1: a JSON object
  `{"regions": [{"id", "value"}, ...]}`, with `value` null where a region had
  nothing to measure). It would take the stitched score map and read the
  regions and the validity band from the run, as `roi` and `score_threshold`
  do, so adding it changes neither the runner nor the loader. The measurement
  itself, per region: count a pixel when its centre is inside the polygon and
  the band calls it valid, and take the share of those that are scored and reach
  the threshold. A region with no valid pixel has no value.
- A `save: <name>` key on any step, a tap that writes that step's value under
  a name and lets the chain continue. A pipeline would then write a map and the
  numbers measured on it: `save: heatmap` on the `stitch`, and the measuring
  step last. The tap is what would bring multiple outputs back, so it needs a
  rule for the all-or-nothing write and for `output_path`, which names one file.
