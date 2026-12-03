# A7.1: First occurrence in an array

Given an unsorted array and a target, return the first zero-based index, or
`-1` for an absent target or an empty array. For `[4, 7, 2, 7]` and target
`7`, the result is `1`. Returning `3` is an error even though it points to
the correct value.

```bash
source .venv/bin/activate
python a7_search/run.py --out runs/a7-search/metrics.json
```

The lab uses PyTorch and the existing [Transformer block](../text_generation/transformer.py).
Use a fresh output filename for a repeat. The run writes `metrics.json` and
`metrics.best.pt` side by side. For each architecture it saves the weights
from the epoch with the lowest validation cross-entropy. The checkpoint
contains both sets of weights and records which model had the lower
validation loss. A tie selects the FFN. The metrics include exact-index
counts for absent, unique and duplicate-target cases.

## What the models see

For the example above, the input positions are `[MISS, 4, 7, 2, 7, PAD, …]`.
Each receives an item embedding, the target embedding and a projected scalar
position. Output slot 0 represents `-1`; slot 2 represents array index 1.
Padding is masked before scoring. The MISS slot remains a valid choice.

| Model | How candidates interact |
|---|---|
| FFN | A shared MLP transforms each candidate. The masked mean provides a global summary for candidate scoring. |
| Transformer | A bidirectional attention block lets each candidate read other candidates before the same pooling and scoring design. |

Neither model receives a computed equality indicator. The same scoring head
is shared over positions within each model. Longer arrays use the same head
and continuous position projection, avoiding output classes whose parameters
were never trained. The FFN is a pooled candidate scorer, rather than a
flattened-input MLP. This experiment compares these two architectures under a
fixed training budget.

Train, validation and familiar test use lengths 3–8 and values 0–15. The
longer split uses lengths 9–12. The narrow-domain split uses lengths 3–8
and values 0–3 to change the duplicate distribution. For each of these
splits, one third of examples have no target, one third have exactly one,
and one third have two or more. Exact input/target pairs are disjoint across
splits. Empty arrays are evaluated separately. For empty input, masking
leaves MISS as the only available choice. This checks the interface contract
and provides no evidence of learned empty-array behavior.

## Experiment with array lengths and values

Edit `settings` in [run.py](run.py). Each split specifies the number of cases,
the allowed array lengths, and the exclusive upper bound for array values
and targets. Python excludes the stop value in `range`, so `range(3, 7)`
allows lengths 3 through 6.

To train and select a checkpoint on lengths 3–6, then measure how well the
selected model handles lengths 7–12, use these settings:

```python
settings = {
    "train": (9000, range(3, 7), VALUES),
    "validation": (1200, range(3, 7), VALUES),
    "test": (2400, range(3, 7), VALUES),
    "longer": (2400, range(7, 13), VALUES),
    "narrow_domain": (1200, range(3, 7), 4),
}
```

In this setup, `test` measures accuracy on new cases of familiar lengths.
Lengths 7–12 are reserved for `longer`, so they play no role in selecting
the checkpoint. The current report gives one aggregate result for that split.
Use lengths 2 through `CAPACITY` (currently 12) in `settings`. The generator
needs room for at least two matches. The separate `empty` check covers length 0.

To vary the value domain, set the third field of a split to `8` for values and
targets 0–7. For example, set it to `8` in both `train` and `validation` and
keep the familiar test split at `8`. A separate test with a wider domain can then
measure how the model handles the newly introduced values. Keep the global
`VALUES = 16` to preserve support for inputs 0–15. If you restrict a split to
very short arrays or a very small value domain, reduce its case count as well.
The generator keeps sampling until it finds enough distinct array/target pairs.

Use a fresh output path to save the results and weights for this configuration.

```bash
python a7_search/run.py --out runs/a7-search/train-lengths-3-6.json
```

## Exact algorithm baselines

Linear search returns the original index in one scan, with worst-case time
O(n). The binary baseline uses a lower bound to return the first index
**in the sorted array** in O(log n). On `[4, 7, 2, 7]`, sorting produces
`[2, 4, 7, 7]`; the first sorted index is 2. Sorting per query adds a
preprocessing cost and changes the index space. For repeated lookups that
must return original indices, one option is to build a table mapping each
value to its earliest original index in one pass. Hash lookup then has
expected constant time and the table consumes extra memory.

## Reference run

Seed 42, 25 CPU epochs. Full counts are in [reference_metrics.json](reference_metrics.json).

| Model | Parameters | Familiar | Longer | Narrow domain | Empty |
|---|---:|---:|---:|---:|---:|
| FFN | 11,617 | 2,400/2,400 | 2,251/2,400 | 1,200/1,200 | 16/16 |
| Transformer | 15,969 | 2,399/2,400 | 2,292/2,400 | 1,200/1,200 | 16/16 |

On longer arrays both models found all 800 misses. Most errors came from
the unique-target cases: 658/800 for FFN and 696/800 for Transformer.
The duplicate-target scores were 793/800 and 796/800. This shows a
length-generalization gap on this particular fixture and training budget.
The parameter counts differ, and the experiment uses one seed.

## Try your own array

Pass a JSON array with up to 12 integers and a target. Values must be in
0–15. Train once with the command above, then reuse the checkpoint for
as many searches as you like. Probe mode loads the weights and runs a
forward pass without generating datasets or training.

```bash
python a7_search/run.py --checkpoint runs/a7-search/metrics.best.pt --array '[4,7,2,7]' --target 7
python a7_search/run.py --checkpoint runs/a7-search/metrics.best.pt --array '[4,7,2,7]' --target 9
```

By default, the probe uses the saved model with the lowest validation loss.
Pass `--model ffn` or `--model transformer` to try a specific architecture.
The output shows the model, its selected epoch, its `predicted_index` and
the exact `linear_search_index` (1 or -1 in these examples). A model can
make a wrong prediction. Use `--array '[]'` for an empty input.

If you only have a JSON report from a run made before checkpoint saving
was added, train once with a fresh `--out` path to create the weights.
You can still pass a probe together with `--out` to include predictions from
both models in a new training report.
