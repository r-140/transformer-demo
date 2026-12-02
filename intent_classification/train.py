"""Train a small bidirectional Transformer on three support intents."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

import torch
from torch import nn

# Keep direct script execution from any working directory.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from text_generation.transformer import Block

LABELS = ("login", "payment", "cancellation")
PAD, UNK = 0, 1
MAX_TOKENS = 48
PROBES = (
    "I cannot log in to cancel my subscription.",
    "Please cancel my plan and refund the last charge.",
    "I opened a ticket yesterday.",
)


def words(text):
    return re.findall(r"\b\w+\b", text.lower())


def load_tickets():
    with Path(__file__).with_name("tickets.tsv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    groups = {}
    seen = set()
    for row in rows:
        key = (row["label"], row["group"])
        normalized = tuple(words(row["text"]))
        if groups.setdefault(key, row["split"]) != row["split"] or normalized in seen:
            raise ValueError(f"Dataset leakage: {row}")
        seen.add(normalized)
    return {split: [r for r in rows if r["split"] == split]
            for split in ("train", "validation", "test")}


def encode(texts, vocab):
    return nn.utils.rnn.pad_sequence(
        [torch.tensor([vocab.get(w, UNK) for w in words(text)[:MAX_TOKENS]] or [UNK])
         for text in texts], batch_first=True, padding_value=PAD)


class IntentEncoder(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.token = nn.Embedding(size, 32, padding_idx=PAD)
        self.position = nn.Embedding(MAX_TOKENS, 32)
        self.encoder = Block(32, heads=4, dropout=0.1, causal=False, ffn_dim=64)
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(32, len(LABELS))

    def forward(self, ids):
        pad = ids.eq(PAD)
        x = self.token(ids) + self.position(torch.arange(ids.size(1), device=ids.device))
        hidden, _ = self.encoder(x, padding_mask=pad)
        hidden = self.norm(hidden)
        pooled = hidden.masked_fill(pad.unsqueeze(-1), 0).sum(1) / (~pad).sum(1, keepdim=True)
        return self.head(pooled)


def batch(rows, vocab):
    return encode([r["text"] for r in rows], vocab), torch.tensor([LABELS.index(r["label"]) for r in rows])


def evaluate(model, rows, vocab):
    model.eval()
    with torch.no_grad():
        x, y = batch(rows, vocab)
        predicted = model(x).argmax(-1).tolist()
    return classification_report(rows, y.tolist(), predicted)


def classification_report(rows, expected, predicted):
    confusion = [[0 for _ in LABELS] for _ in LABELS]
    errors = []
    for row, gold, pred in zip(rows, expected, predicted):
        confusion[gold][pred] += 1
        if gold != pred:
            errors.append({"text": row["text"], "expected": LABELS[gold], "predicted": LABELS[pred]})
    per_class = {}
    for i, label in enumerate(LABELS):
        tp = confusion[i][i]
        actual = sum(confusion[i])
        guessed = sum(row[i] for row in confusion)
        per_class[label] = {"precision": tp / guessed if guessed else 0,
                            "recall": tp / actual if actual else 0,
                            "f1": 2 * tp / (actual + guessed) if actual + guessed else 0}
    return {"accuracy": sum(confusion[i][i] for i in range(len(LABELS))) / len(rows),
            "macro_f1": sum(row["f1"] for row in per_class.values()) / len(LABELS),
            "confusion": confusion, "per_class": per_class, "errors": errors}


def main(model_factory=IntentEncoder, default_out="runs/intent-l3", description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path(default_out))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("--out must be empty")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rows = load_tickets()
    training_words = {word for row in rows["train"] for word in words(row["text"])}
    vocab = {word: i for i, word in enumerate(sorted(training_words), 2)}
    model = model_factory(len(vocab) + 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    x, y = batch(rows["train"], vocab)
    selected = 0
    best = float("inf")
    vx, vy = batch(rows["validation"], vocab)
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = nn.functional.cross_entropy(model(vx), vy).item()
        if loss < best:
            best, selected = loss, epoch
            torch.save({"weights": model.state_dict(), "vocab": vocab, "labels": LABELS}, args.out / "best.pt")
    checkpoint = torch.load(args.out / "best.pt", weights_only=True)
    model.load_state_dict(checkpoint["weights"])
    report = {"labels": LABELS, "seed": args.seed, "selected_epoch": selected,
              "split_sizes": {key: len(value) for key, value in rows.items()},
              **{split: evaluate(model, rows[split], vocab) for split in ("validation", "test")}}
    with torch.no_grad():
        probabilities = model(encode(PROBES, vocab)).softmax(-1).tolist()
    report["unscored_probes"] = [
        {"text": text, "probabilities": dict(zip(LABELS, probs))}
        for text, probs in zip(PROBES, probabilities)]
    output = json.dumps(report, indent=2)
    (args.out / "metrics.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
