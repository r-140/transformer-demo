"""Compare a small CNN and a patch Transformer on printed digits."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import time

from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from text_generation.transformer import Block

SIZE, PATCH, WIDTH = 28, 4, 32
FONTS = {
    "train": ("NimbusSans-Regular.otf", "NimbusRoman-Regular.otf",
              "NimbusMonoPS-Regular.otf", "C059-Roman.otf"),
    "validation": ("P052-Roman.otf",),
    "test": ("URWBookman-Light.otf", "URWGothic-Book.otf"),
}


def render_split(font_dir, names, samples, seed):
    rng = random.Random(seed)
    images, labels, fonts = [], [], []
    for font_index, name in enumerate(names):
        sizes = {size: ImageFont.truetype(str(font_dir / name), size)
                 for size in range(16, 24)}
        for digit in range(10):
            for _ in range(samples):
                font = sizes[rng.randint(16, 23)]
                glyph = str(digit)
                left, top, right, bottom = font.getbbox(glyph)
                x = (SIZE - (right - left)) // 2 - left + rng.randint(-2, 2)
                y = (SIZE - (bottom - top)) // 2 - top + rng.randint(-2, 2)
                image = Image.new("L", (SIZE, SIZE))
                ImageDraw.Draw(image).text((x, y), glyph, font=font, fill=255)
                image = image.rotate(rng.uniform(-12, 12), resample=Image.Resampling.BILINEAR)
                images.append(torch.tensor(list(image.tobytes()), dtype=torch.uint8))
                labels.append(digit)
                fonts.append(font_index)
    pixels = torch.stack(images).reshape(-1, 1, SIZE, SIZE).float() / 255
    return TensorDataset(pixels, torch.tensor(labels), torch.tensor(fonts))


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Linear(32 * 7 * 7, 10)

    def forward(self, pixels):
        return self.head(self.features(pixels).flatten(1))


class DigitTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(PATCH * PATCH, WIDTH)
        self.position = nn.Parameter(torch.empty(1, (SIZE // PATCH) ** 2, WIDTH))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(Block(WIDTH, heads=4, dropout=0.1, causal=False)
                                    for _ in range(2))
        self.norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, 10)

    def forward(self, pixels):
        patches = pixels.unfold(2, PATCH, PATCH).unfold(3, PATCH, PATCH)
        patches = patches.reshape(pixels.size(0), -1, PATCH * PATCH)
        tokens = self.project(patches) + self.position
        for block in self.blocks:
            tokens, _ = block(tokens)
        return self.head(self.norm(tokens).mean(dim=1))


@torch.no_grad()
def evaluate(model, dataset, names):
    model.eval()
    confusion = torch.zeros(10, 10, dtype=torch.long)
    total = torch.zeros(len(names), dtype=torch.long)
    correct = torch.zeros_like(total)
    loss = 0.0
    for pixels, labels, fonts in DataLoader(dataset, batch_size=128):
        logits = model(pixels)
        loss += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        predictions = logits.argmax(dim=1)
        confusion += torch.bincount(labels * 10 + predictions, minlength=100).reshape(10, 10)
        total += torch.bincount(fonts, minlength=len(names))
        correct += torch.bincount(fonts[predictions == labels], minlength=len(names))
    return {"loss": loss / len(dataset), "accuracy": correct.sum().item() / len(dataset),
            "accuracy_by_font": dict(zip(names, (correct / total).tolist())),
            "confusion": confusion.tolist()}


def train(factory, datasets, epochs, seed):
    torch.manual_seed(seed)
    model = factory()
    batches = DataLoader(datasets["train"], batch_size=64, shuffle=True,
                         generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    history = []
    best = float("inf")
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for pixels, labels, _ in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(pixels), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(labels)
        val = evaluate(model, datasets["validation"], FONTS["validation"])
        history.append({"epoch": epoch, "train_loss": train_loss / len(datasets["train"]),
                        "validation_loss": val["loss"], "validation_accuracy": val["accuracy"]})
        if val["loss"] < best:
            best, selected = val["loss"], epoch
            weights = copy.deepcopy(model.state_dict())
    seconds = time.perf_counter() - start
    model.load_state_dict(weights)
    return {"parameters": sum(p.numel() for p in model.parameters()),
            "selected_epoch": selected, "training_and_validation_seconds": seconds,
            "history": history, "test": evaluate(model, datasets["test"], FONTS["test"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path, default=Path("/usr/share/fonts/opentype/urw-base35"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--samples-per-digit-font", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.epochs, args.samples_per_digit_font) < 1:
        parser.error("Use positive epochs and samples per digit/font")
    if args.out.exists():
        parser.error("--out must be a new file")
    paths = [args.font_dir / name for names in FONTS.values() for name in names]
    for path in paths:
        if not path.is_file():
            parser.error(f"Missing font: {path}. Install fonts-urw-base35 or use --font-dir.")
    torch.set_num_threads(1)
    datasets = {split: render_split(args.font_dir, names, args.samples_per_digit_font, args.seed + i)
                for i, (split, names) in enumerate(FONTS.items())}
    report = {"seed": args.seed, "epochs": args.epochs, "fonts": FONTS,
              "font_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              "split_sizes": {key: len(value) for key, value in datasets.items()},
              "models": {name: train(factory, datasets, args.epochs, args.seed)
                         for name, factory in (("cnn", DigitCNN), ("transformer", DigitTransformer))}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    for name, model in report["models"].items():
        print(f"{name}: {model['parameters']:,} params, epoch {model['selected_epoch']}, "
              f"test accuracy {model['test']['accuracy']:.2%}")


if __name__ == "__main__":
    main()
