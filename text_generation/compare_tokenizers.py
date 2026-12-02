"""Compare character and byte BPE on Emma or paired English/Polish dialogues."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from data import digest, prepare
from parallel_dialogues import paired_splits


def pieces(text):
    return re.findall(r" ?[^\W\d_]+| ?\d+|[^\s\w]|_|\s", text)


def merge(ids, pair, replacement):
    result = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            result.append(replacement)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return tuple(result)


class ByteBPE:
    def __init__(self):
        self.vocab = [bytes([i]) for i in range(256)]
        self.rules = []

    def fit(self, documents, merges):
        counts = Counter(tuple(piece.encode()) for doc in documents for piece in pieces(doc))
        for _ in range(merges):
            pairs = Counter()
            for ids, count in counts.items():
                for pair in zip(ids, ids[1:]):
                    pairs[pair] += count
            if not pairs:
                break
            pair = min(pairs, key=lambda p: (-pairs[p], p))
            if pairs[pair] < 2:
                break
            replacement = len(self.vocab)
            self.vocab.append(self.vocab[pair[0]] + self.vocab[pair[1]])
            self.rules.append(pair)
            updated = Counter()
            for ids, count in counts.items():
                updated[merge(ids, pair, replacement)] += count
            counts = updated

    def encode(self, text):
        result = []
        for piece in pieces(text):
            ids = tuple(piece.encode())
            for replacement, pair in enumerate(self.rules, 256):
                if len(ids) < 2:
                    break
                ids = merge(ids, pair, replacement)
            result.extend(ids)
        return result

    def decode(self, ids, errors="strict"):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors=errors)


def compare(splits, vocab, merges, context, sample="Emma looked at the window."):
    bpe = ByteBPE()
    bpe.fit(splits["train"], merges)
    known = set(vocab[1:])
    report = {"context_tokens": context, "char_vocab_including_unk": len(vocab),
              "bpe_vocab": len(bpe.vocab), "bpe_merges": len(bpe.rules), "splits": {}}
    for split, docs in splits.items():
        characters = sum(map(len, docs))
        unknown = sum(c not in known for doc in docs for c in doc)
        bpe_tokens = 0
        prefix_chars = 0
        for doc in docs:
            ids = bpe.encode(doc)
            if bpe.decode(ids) != doc:
                raise RuntimeError("BPE round trip changed the input")
            bpe_tokens += len(ids)
            prefix_chars += len(bpe.decode(ids[:context], errors="ignore"))
        body = "".join(json.dumps({"text": doc}, ensure_ascii=False) + "\n" for doc in docs)
        report["splits"][split] = {
            "documents": len(docs), "sha256": digest(body), "characters": characters,
            "char_tokens": characters, "char_unknown": unknown,
            "char_coverage": 1 - unknown / characters,
            "bpe_tokens": bpe_tokens, "bpe_unknown": 0,
            "bpe_chars_per_token": characters / bpe_tokens,
            "mean_chars_in_char_prefix": sum(min(len(doc), context) for doc in docs) / len(docs),
            "mean_chars_in_bpe_prefix": prefix_chars / len(docs),
        }
    report["example"] = {"text": sample, "characters": list(sample),
                         "bpe_pieces": [show_piece(bpe.vocab[i]) for i in bpe.encode(sample)]}
    return report


def show_piece(piece):
    try:
        return piece.decode("utf-8")
    except UnicodeDecodeError:
        return "bytes:" + piece.hex()


def compare_dialogues(merges, context):
    samples = {"en": "I'll buy you a warm turtleneck.", "pl": "Kupię ci ciepły golf."}
    reports = {}
    for language, splits in paired_splits().items():
        vocab = ["<UNK>"] + sorted(set("".join(splits["train"])))
        reports[language] = compare(splits, vocab, merges, context, samples[language])
    return {"corpus": "paired gift dialogues", "split_unit": "gift", "languages": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", help="Raw NLTK Gutenberg austen-emma.txt")
    parser.add_argument("--paired-dialogues", action="store_true", help="Compare the built-in English/Polish corpus")
    parser.add_argument("--merges", type=int, default=128)
    parser.add_argument("--context", type=int, default=64)
    args = parser.parse_args()
    if args.merges < 0 or args.context < 1:
        parser.error("Use nonnegative merges and positive context")
    if (args.source is None) == (not args.paired_dialogues):
        parser.error("Provide either an Emma source file or --paired-dialogues")
    if args.paired_dialogues:
        print(json.dumps(compare_dialogues(args.merges, args.context), indent=2, ensure_ascii=False))
        return
    raw = args.source.read_text(encoding="utf-8")
    chapters = re.split(r"^CHAPTER [IVXLCDM]+[ \t]*$", raw, flags=re.M)[1:]
    splits, vocab = prepare([" ".join(chapter.split()) for chapter in chapters], seed=42)
    print(json.dumps(compare(splits, vocab, args.merges, args.context), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
