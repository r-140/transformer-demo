"""L4: fine-tune BERT Tiny or run a matched random-initialization control."""
import argparse
import copy
import json
from pathlib import Path
import time

import torch
from torch.nn.functional import cross_entropy
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from train import LABELS, PROBES, classification_report, load_tickets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="prajjwal1/bert-tiny")
    parser.add_argument("--revision", default="6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837")
    parser.add_argument("--init", choices=("pretrained", "random"), default="pretrained")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0:
        parser.error("Use positive epochs and learning rate")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be empty")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rows = load_tickets()
    options = dict(revision=args.revision, trust_remote_code=False)
    tokenizer = BertTokenizerFast.from_pretrained(args.model, **options)
    config = BertConfig.from_pretrained(args.model, **options, num_labels=len(LABELS),
                                        id2label=dict(enumerate(LABELS)))
    config.label2id = {label: i for i, label in enumerate(LABELS)}
    if args.init == "pretrained":
        model = BertForSequenceClassification.from_pretrained(args.model, config=config, **options)
    else:
        model = BertForSequenceClassification(config)

    def inputs(texts):
        return tokenizer(texts, padding=True, truncation=True, max_length=48, return_tensors="pt")

    def labels(split):
        return torch.tensor([LABELS.index(row["label"]) for row in rows[split]])

    train_x = inputs([row["text"] for row in rows["train"]])
    val_x = inputs([row["text"] for row in rows["validation"]])
    train_y, val_y = labels("train"), labels("validation")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_loss = float("inf")
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        cross_entropy(model(**train_x).logits, train_y).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = cross_entropy(model(**val_x).logits, val_y).item()
        if loss < best_loss:
            best_loss, selected = loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
    seconds = time.perf_counter() - started
    model.load_state_dict(best_weights)
    model.eval()
    report = {"labels": LABELS, "model": args.model, "revision": args.revision,
              "initialization": args.init, "seed": args.seed, "epochs": args.epochs,
              "learning_rate": args.lr, "selected_epoch": selected,
              "validation_loss": best_loss, "training_seconds": seconds,
              "parameters": sum(p.numel() for p in model.parameters()),
              "split_sizes": {key: len(value) for key, value in rows.items()}}
    with torch.no_grad():
        for split in ("validation", "test"):
            logits = model(**inputs([row["text"] for row in rows[split]])).logits
            report[split] = classification_report(rows[split], labels(split).tolist(),
                                                   logits.argmax(-1).tolist())
        probabilities = model(**inputs(list(PROBES))).logits.softmax(-1).tolist()
    report["unscored_probes"] = [
        {"text": text, "probabilities": dict(zip(LABELS, probs))}
        for text, probs in zip(PROBES, probabilities)]
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    output = json.dumps(report, indent=2)
    (args.out / "metrics.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
