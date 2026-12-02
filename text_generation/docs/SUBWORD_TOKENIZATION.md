# L2: characters versus byte pair encoding (BPE)

This first L2 experiment compares tokenizers on the same English chapter split
as [L1](EXPERIMENTS.md). It measures representation and context coverage.
Training a language model on the new tokens is a separate comparison.
For the algorithm and a worked example, see the [Byte Pair Encoding guide](BYTE_PAIR_ENCODING.md).

| Tokenizer | Vocabulary entries | Test tokens | Test unknowns | Mean characters in the first 64 tokens |
|---|---:|---:|---:|---:|
| L1 characters with UNK | 74 | 92,220 | 2 | 64.0 |
| Byte BPE, 128 merges | 384 | 48,938 | 0 | 123.2 |

On the six held-out chapters of *Emma*, byte BPE with 128 merges reduced the
token count by 47%. The first 64 BPE tokens covered an average of 123 characters
per chapter, compared with 64 for character-level tokenization.

The BPE vocabulary starts with all 256 byte values. On training chapters, each
step merges the most frequent adjacent pair within a pretokenized piece.
The learned rules are reused unchanged on validation and test chapters.
A leading space can merge into the word that follows it. The base byte
vocabulary preserves unseen UTF-8 characters, including those split across
multiple tokens.

For example, the 26 characters in `Emma looked at the window.` become 13
tokens. Here `␠` makes leading spaces visible.

```text
E | mma | ␠l | oo | k | ed | ␠at | ␠the | ␠w | in | d | ow | .
```

With a fixed token budget, BPE covers almost twice as much text in this run.
The vocabulary also grows, so a model of the same hidden width would have
larger input embeddings and output projections. The context statistic averages
the first 64 tokens of each test chapter. It can differ from the whole-split
average of 1.884 characters per BPE token.

Run from the repository root with Python's standard library. The source is
`gutenberg/austen-emma.txt` from the
[NLTK Gutenberg corpus](https://github.com/nltk/nltk_data/blob/gh-pages/packages/corpora/gutenberg.zip).
Its SHA-256 and chapter split hashes are recorded in the L1 experiment log.

Download the NLTK Gutenberg corpus, extract Jane Austen’s Emma, and compare character-level tokenization with byte BPE on the same chapter split used in L1. The script learns 128 BPE merges from the training chapters and reports how many characters fit in a 64-token context for each tokenizer.

```bash
python3 -m venv .venv
source .venv/bin/activate

mkdir -p data/l2

curl -fL https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip \
  -o data/l2/gutenberg.zip

unzip -p data/l2/gutenberg.zip gutenberg/austen-emma.txt \
  > data/l2/austen-emma.txt

python3 text_generation/compare_tokenizers.py data/l2/austen-emma.txt \
  --merges 128 --context 64
```

The report includes the split hashes, token totals, unknown counts, context
coverage and exact UTF-8 round-trip checks. When comparing trained models on
different tokenizers, report bits per character over the same underlying text.
Per-token perplexity measures different prediction units across these models.

## English versus Polish on paired dialogues

Run from the repository root. This mode uses a built-in fixture and requires
no external data or third-party Python packages.

```bash
python3 text_generation/compare_tokenizers.py --paired-dialogues --merges 128 --context 64
```

Add `> tokenizer-report.json` to save the JSON report. Use `--merges` to change
the BPE vocabulary budget and `--context` to change the prefix token budget.
For the original English novel comparison, pass the path to the raw
`austen-emma.txt` as shown above instead of `--paired-dialogues`.

The fixture pairs 256 Polish gift dialogues with English translations.
Both versions of a dialogue go into the same split. Splitting by gift gives
192 train, 32 validation and 32 test dialogues per language. Each tokenizer
is fitted on its own language's training split with the same merge budget.
The test gift is held out. The prompts and reply templates recur across splits,
so the results describe this fixture rather than either language in general.

| Held-out dialogues | English | Polish |
|---|---:|---:|
| Character vocabulary including UNK | 41 | 49 |
| Character tokens | 5,820 | 5,252 |
| BPE vocabulary | 384 | 384 |
| BPE tokens | 2,348 | 2,292 |
| Characters per BPE token | 2.48 | 2.29 |
| Mean characters in first 64 BPE tokens | 155.4 | 148.8 |
| Unknown tokens, characters / BPE | 0 / 0 | 0 / 0 |

Polish uses fewer BPE tokens per whole dialogue in this pair set. Its text is
also shorter in characters. The characters-per-token ratio answers a different
question and is higher for English here. The JSON reports both measurements,
split hashes and an example segmentation. Pieces containing partial UTF-8
sequences are shown in hexadecimal.
