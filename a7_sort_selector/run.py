"""A7.4: select a feasible sorting algorithm and execute it in Python."""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import platform
import random
from statistics import median
from time import perf_counter_ns

import torch
from torch import nn

if __package__:
    from .algorithms import ALGORITHMS, auxiliary_slots, feasible, verify
else:
    from algorithms import ALGORITHMS, auxiliary_slots, feasible, verify


NAMES = tuple(ALGORITHMS)
FEATURES = 6
NEAR_TIE = 1.10
FAMILIES = ("random", "nearly_sorted", "reverse", "few_keys")
SIZES = (32, 96, 256)


@dataclass
class Case:
    values: tuple
    stable: bool
    budget: int


def describe(case):
    values = case.values
    n = len(values)
    span = max(values) - min(values) + 1 if n else 0
    # Sample adjacent pairs and keys at evenly spaced positions.
    pairs = min(64, max(0, n - 1))
    positions = [i * (n - 1) // pairs for i in range(pairs)]
    sample = [values[i] for i in positions]
    duplicates = 1 - len(set(sample)) / len(sample) if sample else 0
    disorder = (sum(values[i] > values[i + 1] for i in positions)
                / len(positions) if positions else 0)
    features = [math.log2(n + 1), math.log2(span + 1), duplicates, disorder,
                float(case.stable), case.budget / max(n, 1)]
    return features, span, feasible(n, span, case.stable, case.budget)


def heuristic(features, candidates):
    length, span, _, disorder, _, _ = features
    if "insertion" in candidates and (length <= math.log2(33) or disorder < 0.06):
        return "insertion"
    if "counting" in candidates and span <= length + 1:
        return "counting"
    return next(name for name in ("merge", "heap", "insertion", "counting")
                if name in candidates)


def model():
    return nn.Sequential(nn.Linear(FEATURES, 24), nn.ReLU(), nn.Linear(24, len(NAMES)))


def mask_for(candidates):
    return [name in candidates for name in NAMES]


def make_values(family, n, rng):
    if family == "few_keys":
        return tuple(rng.randrange(8) for _ in range(n))
    if family == "sawtooth":
        return tuple((i + rng.randrange(3)) % max(4, n // 8) for i in range(n))
    values = [rng.randrange(-2 * n, 2 * n) for _ in range(n)]
    if family == "reverse":
        values.sort(reverse=True)
    if family == "nearly_sorted":
        values.sort()
        for _ in range(max(1, n // 32)):
            i = rng.randrange(n - 1)
            values[i], values[i + 1] = values[i + 1], values[i]
    return tuple(values)


def make_cases(families, sizes, per_cell, rng, seen):
    cases = []
    for family in families:
        for n in sizes:
            for i in range(per_cell):
                while (values := make_values(family, n, rng)) in seen:
                    pass
                seen.add(values)
                cases.append(Case(values, bool(i % 2), (0, n, 8 * n)[i % 3]))
    return cases


def benchmark(case, repeats, rng):
    _, _, candidates = describe(case)
    original = list(zip(case.values, range(len(case.values))))
    expected = sorted(original, key=lambda row: row[0])
    timings = {name: [] for name in candidates}
    for _ in range(repeats):
        rng.shuffle(candidates)
        for name in candidates:
            working = original.copy()
            start = perf_counter_ns()
            ALGORITHMS[name](working)
            timings[name].append(perf_counter_ns() - start)
            verify(working, expected, case.stable)
    return {name: median(samples) for name, samples in timings.items()}


def label_tensors(cases, timings):
    descriptions = [describe(case) for case in cases]
    masks, targets = [], []
    for (_, _, candidates), measured in zip(descriptions, timings):
        limit = min(measured.values()) * NEAR_TIE
        good = [name in measured and measured[name] <= limit for name in NAMES]
        targets.append([float(flag) / sum(good) for flag in good])
        masks.append(mask_for(candidates))
    return (torch.tensor([features for features, _, _ in descriptions]),
            torch.tensor(masks), torch.tensor(targets))


def fit(train, validation, epochs):
    net = model()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
    x, mask, targets = train
    vx, vm, vt = validation
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        # A finite floor keeps the soft-label cross-entropy defined for masked classes.
        loss = nn.functional.cross_entropy(net(x).masked_fill(~mask, -1e9), targets)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            validation_loss = nn.functional.cross_entropy(
                net(vx).masked_fill(~vm, -1e9), vt).item()
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            weights = {name: tensor.clone() for name, tensor in net.state_dict().items()}
    net.load_state_dict(weights)
    return net.eval(), best_epoch


@torch.inference_mode()
def rank(net, features, candidates):
    logits = net(torch.tensor(features)).masked_fill(~torch.tensor(mask_for(candidates)), -torch.inf)
    scores = logits.softmax(dim=-1).tolist()
    return sorted(((name, scores[NAMES.index(name)]) for name in candidates),
                  key=lambda option: option[1], reverse=True)


def execute(case, policy):
    start = perf_counter_ns()
    if policy is None:
        # Insertion is always feasible and needs no feature extraction.
        name, span = "insertion", 0
    else:
        features, span, candidates = describe(case)
        name = policy(features, candidates)
        if name not in candidates:
            raise RuntimeError("Policy selected an infeasible algorithm")
    selection_ns = perf_counter_ns() - start
    rows = list(zip(case.values, range(len(case.values))))
    ALGORITHMS[name](rows)
    total_ns = perf_counter_ns() - start
    expected = sorted(zip(case.values, range(len(case.values))), key=lambda row: row[0])
    verify(rows, expected, case.stable)
    return name, rows, selection_ns, total_ns, auxiliary_slots(name, len(rows), span)


def report_split(cases, timings, policies, repeats, rng):
    results = {name: [] for name in policies}
    for case, measured in zip(cases, timings):
        samples = {name: [] for name in policies}
        order = list(policies)
        for _ in range(repeats):
            rng.shuffle(order)
            for name in order:
                samples[name].append(execute(case, policies[name]))
        for name, runs in samples.items():
            selected, rows, _, _, slots = runs[0]
            ratio = measured[selected] / min(measured.values())
            stable_order = rows == sorted(rows)
            results[name].append((median(row[2] for row in runs),
                                  median(row[3] for row in runs), ratio, slots, stable_order))
    return {name: {
        "verified_cases": len(rows),
        "requirement_violations": 0,
        "stable_order_cases": sum(row[4] for row in rows),
        "median_selection_us": median(row[0] for row in rows) / 1000,
        "median_total_us": median(row[1] for row in rows) / 1000,
        "mean_sort_regret_pct": 100 * sum(row[2] - 1 for row in rows) / len(rows),
        "near_best_cases": sum(row[2] <= NEAR_TIE for row in rows),
        "peak_auxiliary_slots": max(row[3] for row in rows),
    } for name, rows in results.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--out", type=Path, help="New metrics JSON path")
    modes.add_argument("--checkpoint", type=Path, help="Load a saved selector")
    parser.add_argument("--array", help="JSON array of integer keys")
    parser.add_argument("--stable", action="store_true", help="Require a stable sort")
    parser.add_argument("--aux-slots", type=int, default=0, help="Auxiliary list slot budget")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.checkpoint:
        try:
            values = json.loads(args.array) if args.array is not None else None
        except json.JSONDecodeError:
            parser.error("--array must be a JSON array")
        if not isinstance(values, list) or any(type(value) is not int for value in values):
            parser.error("--array must be a JSON array of integers")
        if args.aux_slots < 0:
            parser.error("--aux-slots must be nonnegative")
        if not args.checkpoint.is_file():
            parser.error(f"checkpoint file does not exist: {args.checkpoint}")
        net = model().eval()
        net.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu"))
        case = Case(tuple(values), args.stable, args.aux_slots)
        features, _, candidates = describe(case)
        ranking = rank(net, features, candidates)
        selected, rows, _, _, slots = execute(case, lambda *_: ranking[0][0])
        print(json.dumps({"algorithm": selected, "ranking": ranking,
                          "sorted_keys": [key for key, _ in rows],
                          "original_indices": [index for _, index in rows],
                          "auxiliary_slots": slots}, indent=2))
        return
    if args.array is not None or args.stable or args.aux_slots:
        parser.error("--array, --stable and --aux-slots are for checkpoint mode")
    if args.repeats < 1 or args.epochs < 1:
        parser.error("--epochs and --repeats must be positive")
    checkpoint = args.out.with_suffix(".best.pt")
    if args.out.exists() or checkpoint.exists():
        parser.error("--out and its sibling checkpoint must be new paths")

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    seen = set()
    splits = {
        "train": make_cases(FAMILIES, SIZES, 30, rng, seen),
        "validation": make_cases(FAMILIES, SIZES, 6, rng, seen),
        "test": make_cases(FAMILIES, SIZES, 12, rng, seen),
        "unseen_family": make_cases(("sawtooth",), SIZES, 12, rng, seen),
        "unseen_size": make_cases(FAMILIES, (160, 512), 12, rng, seen),
    }
    timings = {split: [benchmark(case, args.repeats, rng) for case in cases]
               for split, cases in splits.items()}
    net, epoch = fit(label_tensors(splits["train"], timings["train"]),
                     label_tensors(splits["validation"], timings["validation"]), args.epochs)
    policies = {
        "fixed_insertion": None,
        "fixed_merge_else_insertion": lambda _, candidates:
        "merge" if "merge" in candidates else "insertion",
        "heuristic": heuristic,
        "learned": lambda features, candidates: rank(net, features, candidates)[0][0],
    }
    report = {
        "seed": args.seed, "epochs": args.epochs, "selected_epoch": epoch,
        "repeats": args.repeats, "python": platform.python_version(),
        "platform": platform.platform(), "torch": str(torch.__version__),
        "split_sizes": {split: len(cases) for split, cases in splits.items()},
        "splits": {split: report_split(splits[split], timings[split], policies, args.repeats, rng)
                   for split in ("test", "unseen_family", "unseen_size")},
        "checkpoint": checkpoint.name,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.open("xb") as file:
        torch.save(net.state_dict(), file)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
