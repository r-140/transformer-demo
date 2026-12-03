"""A7.1: predict the first index, with exact search as the oracle."""
import argparse
from bisect import bisect_left
import copy
import json
from pathlib import Path
import random
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from text_generation.transformer import Block


VALUES, CAPACITY, WIDTH = 16, 12, 32
PAD, MISS = VALUES, VALUES + 1


def first_index(array, target):
    return next((i for i, value in enumerate(array) if value == target), -1)


def first_index_sorted(array, target):
    """Return first index in an already sorted array."""
    i = bisect_left(array, target)
    return i if i < len(array) and array[i] == target else -1


def sample_cases(size, lengths, seed, seen, domain=VALUES):
    rng = random.Random(seed)
    examples = []
    while len(examples) < size:
        mode = len(examples) % 3
        n = rng.choice(lengths)
        target = rng.randrange(domain)
        others = [v for v in range(domain) if v != target]
        array = [rng.choice(others) for _ in range(n)]
        count = (0, 1, rng.randint(2, n))[mode]
        for i in rng.sample(range(n), count):
            array[i] = target
        key = (tuple(array), target)
        if key not in seen:
            seen.add(key)
            examples.append(key)
    return examples


def encode_array(array):
    return [MISS, *array, *([PAD] * (CAPACITY - len(array)))]


def tensors(cases):
    ids, queries, labels, counts = [], [], [], []
    for array, target in cases:
        answer = first_index(array, target)
        ids.append(encode_array(array))
        queries.append(target)
        labels.append(answer + 1)
        counts.append(array.count(target))
    return TensorDataset(*(torch.tensor(x) for x in (ids, queries, labels, counts)))


class SearchModel(nn.Module):
    def __init__(self, transformer):
        super().__init__()
        self.item = nn.Embedding(VALUES + 2, WIDTH)
        self.query = nn.Embedding(VALUES, WIDTH)
        self.position = nn.Linear(1, WIDTH)
        self.block = Block(WIDTH, heads=4, dropout=0.0, causal=False) if transformer else None
        self.local = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(),
                                   nn.Linear(4 * WIDTH, WIDTH)) if not transformer else None
        self.score = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 1))

    def forward(self, ids, query):
        pad = ids.eq(PAD)
        positions = torch.arange(ids.size(1), device=ids.device, dtype=torch.float32)
        x = self.item(ids) + self.query(query)[:, None] + self.position((positions / CAPACITY)[:, None])
        if self.block is not None:
            x, _ = self.block(x, padding_mask=pad)
        else:
            x = x + self.local(x)
        mean = x.masked_fill(pad[..., None], 0).sum(1) / (~pad).sum(1, keepdim=True)
        logits = self.score(torch.cat((x, mean[:, None].expand_as(x)), dim=-1)).squeeze(-1)
        return logits.masked_fill(pad, float("-inf"))


@torch.no_grad()
def evaluate(model, dataset):
    model.eval()
    totals = {key: [0, 0] for key in ("all", "absent", "unique", "duplicates")}
    loss = 0.0
    for ids, query, labels, counts in DataLoader(dataset, batch_size=256):
        out = model(ids, query)
        loss += nn.functional.cross_entropy(out, labels, reduction="sum").item()
        correct = out.argmax(-1).eq(labels)
        for key, mask in (("all", counts.ge(0)), ("absent", counts.eq(0)),
                          ("unique", counts.eq(1)), ("duplicates", counts.gt(1))):
            totals[key][0] += correct[mask].sum().item()
            totals[key][1] += mask.sum().item()
    return {"loss": loss / len(dataset),
            **{key: {"correct": hit, "total": n} for key, (hit, n) in totals.items()}}


def train(kind, datasets, epochs, seed):
    torch.manual_seed(seed)
    model = SearchModel(transformer=kind == "transformer")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    loader = DataLoader(datasets["train"], batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for ids, query, labels, _ in loader:
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(ids, query), labels).backward()
            optimizer.step()
        loss = evaluate(model, datasets["validation"])["loss"]
        if loss < best:
            best, selected = loss, epoch
            weights = copy.deepcopy(model.state_dict())
    model.load_state_dict(weights)
    report = {"parameters": sum(p.numel() for p in model.parameters()),
              "selected_epoch": selected,
              "splits": {key: evaluate(model, ds) for key, ds in datasets.items() if key != "train"}}
    return report, weights


@torch.inference_mode()
def predict_index(kind, weights, probe):
    model = SearchModel(transformer=kind == "transformer")
    model.load_state_dict(weights)
    model.eval()
    array, target = probe
    ids, query = torch.tensor([encode_array(array)]), torch.tensor([target])
    return model(ids, query).argmax(dim=-1).item() - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="Train and write a new metrics JSON")
    mode.add_argument("--checkpoint", type=Path, help="Load saved weights for a probe")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--array", help="Probe array as JSON, e.g. '[4, 7, 2, 7]'")
    parser.add_argument("--target", type=int, help="Probe value to find")
    parser.add_argument("--model", choices=("best", "ffn", "transformer"),
                        default="best", help="Model to load in checkpoint mode")
    args = parser.parse_args()
    probe = None
    if (args.array is None) != (args.target is None):
        parser.error("--array and --target must be supplied together")
    if args.array is not None:
        try:
            array = json.loads(args.array)
        except json.JSONDecodeError:
            parser.error("--array must be a JSON array")
        if (not isinstance(array, list) or len(array) > CAPACITY
                or any(type(value) is not int or not 0 <= value < VALUES for value in array)):
            parser.error("--array must contain up to 12 integers from 0 to 15")
        if not 0 <= args.target < VALUES:
            parser.error("--target must be an integer from 0 to 15")
        probe = (array, args.target)
    torch.set_num_threads(1)
    if args.checkpoint is not None:
        if probe is None:
            parser.error("--checkpoint requires --array and --target")
        if not args.checkpoint.is_file():
            parser.error(f"checkpoint file does not exist: {args.checkpoint}")
        array, target = probe
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        name = checkpoint["best_model"] if args.model == "best" else args.model
        saved = checkpoint["models"][name]
        print(json.dumps({"model": name, "selected_epoch": saved["selected_epoch"],
                          "array": array, "target": target,
                          "predicted_index": predict_index(name, saved["weights"], probe),
                          "linear_search_index": first_index(array, target)}, indent=2))
        return
    if args.model != "best":
        parser.error("--model requires --checkpoint")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.out.exists():
        parser.error("--out must be a new file")
    checkpoint_path = args.out.with_suffix(".best.pt")
    if checkpoint_path.exists():
        parser.error(f"checkpoint output already exists: {checkpoint_path}")
    seen = set()
    settings = {"train": (9000, range(3, 9), VALUES),
                "validation": (1200, range(3, 9), VALUES),
                "test": (2400, range(3, 9), VALUES),
                "longer": (2400, range(9, 13), VALUES),
                "narrow_domain": (1200, range(3, 9), 4)}
    cases = {split: sample_cases(size, lengths, args.seed + i, seen, domain)
             for i, (split, (size, lengths, domain)) in enumerate(settings.items())}
    cases["empty"] = [((), target) for target in range(VALUES)]
    datasets = {key: tensors(rows) for key, rows in cases.items()}
    for rows in cases.values():
        for array, target in rows:
            ordered = sorted(array)
            assert first_index_sorted(ordered, target) == first_index(ordered, target)
    models, saved_models = {}, {}
    for name in ("ffn", "transformer"):
        result, weights = train(name, datasets, args.epochs, args.seed)
        models[name] = result
        saved_models[name] = {"weights": weights, "selected_epoch": result["selected_epoch"]}
        if probe is not None:
            result["probe_index"] = predict_index(name, weights, probe)
    best_model = min(models, key=lambda name: models[name]["splits"]["validation"]["loss"])
    report = {"seed": args.seed, "epochs": args.epochs,
              "best_model": best_model, "checkpoint": checkpoint_path.name,
              "linear_oracle": "Exact labels for original unsorted arrays",
              "binary_check": "Exact first position in separately sorted arrays",
              "models": models}
    if probe is not None:
        array, target = probe
        report["probe"] = {"array": array, "target": target,
                           "linear_search_index": first_index(array, target)}
        print("probe:", report["probe"],
              {name: result["probe_index"] for name, result in report["models"].items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("xb") as file:
        torch.save({"best_model": best_model, "models": saved_models}, file)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(f"saved checkpoint: {checkpoint_path} (best by validation loss: {best_model})")
    for name, result in report["models"].items():
        print(name, {k: v["all"] for k, v in result["splits"].items()})


if __name__ == "__main__":
    main()
