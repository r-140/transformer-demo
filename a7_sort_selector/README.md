# A7.4 — Learn to choose a sorting algorithm

A small FFN ranks feasible Python sorting implementations for arrays of integer
keys. The selected algorithm sorts records `(key, original_index)`. The original
indices let us verify that no records disappeared and that equal keys retain
their order when stability is required.

```bash
source .venv/bin/activate
python a7_sort_selector/run.py --out runs/a7-sort/metrics.json
```

This saves the report and `metrics.best.pt` side by side. Use a fresh output
path for each new benchmark. PyTorch is the only external dependency.

## How a request runs

```mermaid
flowchart TD
    Input["Integer array and requirements"] --> Features["Measure size, key span and sampled disorder"]
    Features --> Filter["Filter by stability and auxiliary slots"]
    Filter --> Rank["Rank feasible algorithms"]
    Rank --> Sort["Run the chosen implementation"]
    Sort --> Verify["Check against Python's stable sorted result"]
```

| Implementation | Stable | Extra list slots |
|---|---|---:|
| Insertion sort | Yes | 0 |
| Bottom-up merge sort | Yes | n |
| Counting sort | Yes | n + key span |
| Heap sort | No guarantee | 0 |

Key span is maximum minus minimum plus one for nonempty input. The budget
counts the peak number of elements allocated in auxiliary algorithm lists.
The working list, scalar temporaries, Python object overhead, and selector
allocations are outside this budget. A zero-slot budget still allows insertion
and, when stability is optional, heap sort. Feature extraction scans the input
for the exact key span and samples up to 64 positions for duplicate frequency
and adjacent inversions. [Implementations and constraints](algorithms.py) ·
[Features, training and evaluation](run.py)

## How the training labels are made

Each array is benchmarked against all feasible candidates with independent
working copies, shuffled execution order and median elapsed sort time. All
candidates within 10% of the fastest measured time receive equal target
weight. The FFN learns this distribution with masked cross-entropy, and the
checkpoint is selected by validation loss. Ranking scores describe the
model's preference among feasible options. They are not timing predictions
or calibrated probabilities of being fastest.

Training, validation and the ordinary test use separate input arrays from
four families (random, nearly sorted, reverse and few keys) and sizes 32, 96
and 256. The unseen-family split uses noisy sawtooth arrays at the same sizes.
The unseen-size split uses the familiar families at sizes 160 and 512. The
budget and stability requirements vary independently of the array contents.
Labels depend on this machine, the Python implementations and timing noise.
Run separately on another machine to assess transfer across hardware.

## How to read the report

- `verified_cases` counts outputs that matched the reference in key order and
  record preservation, including stable order when required. An invalid
  selection or incorrect result aborts the run.
- `median_selection_us` includes the feature scan, hard filter and policy.
  Fixed insertion skips the scan and filter because it is always feasible.
  `median_total_us` also includes building the working records and running the
  sort. Both metrics exclude reference verification and training.
- `mean_sort_regret_pct` is the mean of
  `100 * (selected sort time / fastest feasible sort time - 1)` per array.
  Both times come from the same benchmark table. `near_best_cases` counts
  selections within 10% of that measured best.
- `peak_auxiliary_slots` uses the algorithm accounting in the table.
  `stable_order_cases` counts observed preservation of tie order even on
  requests that allowed an unstable algorithm.

Compare the FFN with the fixed insertion, fixed merge with feasible fallback
and hand-written heuristic policies. A smaller regret can coexist with
higher total latency when the network costs more than sorting time saved.
All timed sort implementations use Python loops. Python's native `sorted`
is the correctness reference and is outside the timing comparison.

## Sort your own array with the saved selector

```bash
python a7_sort_selector/run.py --checkpoint runs/a7-sort/metrics.best.pt \
  --array '[4,1,4,0,1]' --stable --aux-slots 12
```

For this request, the sorted keys are `[0,1,1,4,4]` and the original indices
are `[3,1,4,0,2]`. With `--stable --aux-slots 0`, insertion is the only
feasible choice. The checkpoint command runs without generating datasets,
benchmarking candidates or retraining.
