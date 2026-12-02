# Experiment log and next decisions

## L1 initial run

Two shared-corpus CPU comparisons, each with seed 42, context 64, batch 32,
random-start training windows and the existing model defaults. LSTM and
Transformer see the same sampled windows within each corpus. Checkpoints were
selected by minimum validation cross-entropy, then scored on test.

- **Demo** uses the built-in synthetic template corpus (921/115/116 documents),
  with 30 epochs and 50 steps per epoch. Related templates cross the splits.
- **Emma** uses Jane Austen’s novel from the [NLTK Gutenberg corpus](https://github.com/nltk/nltk_data/blob/gh-pages/packages/corpora/gutenberg.zip).
  Split at chapter headings, discard the preamble, collapse whitespace within
  each chapter, and pass the 55 chapter strings to `prepare_data.py` separated
  by blank lines. The seed-42 split is 44/5/6 chapters. Runs use 12 epochs and
  40 steps per epoch. This measures generalization to held-out chapters in one
  novel. The source `austen-emma.txt` SHA-256 is
  `71b0923d75fcf2f1faa897b22da8de8e2476d7478a2b22388eb58a3420e00215`.

| Corpus | Model | Parameters | Selected epoch | Validation CE | Test CE | Test PPL | Test character accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| demo | lstm | 238,951 | 30 | 0.098 | 0.099 | 1.10 | 96.3% |
| demo | transformer | 109,223 | 25 | 0.104 | 0.104 | 1.11 | 96.3% |
| emma | lstm | 245,706 | 12 | 1.969 | 1.992 | 7.33 | 43.7% |
| emma | transformer | 113,738 | 12 | 2.222 | 2.242 | 9.41 | 34.9% |

Samples use 200 generated characters and decoding seed 42. The longest exact
training fragment is a substring overlap diagnostic. Timing from concurrent
runs is unsuitable for an isolated throughput comparison.

Reproduce with [data preparation](../prepare_data.py), [training](../train.py),
[test evaluation](../evaluate.py) and [sampling](../generate.py).
For Emma, add `--epochs 12 --steps-per-epoch 40` to both training commands.
Use `--temperature 0 --top-k 0` for greedy, `--temperature 0.8 --top-k 0`
for temperature-only sampling, and `--temperature 0.8 --top-k 10` for both.


### Demo samples

Prompt: `On a rainy morning, Ada`. Split hashes:

- train: `d50874183b5cb53f2809805daae47820da68dd9ca06ef0b259ba7db7d0659b28`
- validation: `95407daeb3bc193a6a48d7d28fd591aca6cfa01c7ffe2c9e4d2dfc2932213f4f`
- test: `9fa6bc75823704760380ecd97fd14dae5e4739a88d2eec4c70dd6072e40d5a26`

| Model | Decoding | Repeated 4-grams | Longest exact training fragment | First 80 generated characters |
|---|---|---:|---:|---|
| lstm | Greedy | 7.6% | 200 | walked to the station. There was a clock on a wooden table. Clara stopped to lo |
| lstm | T=0.8 | 6.1% | 172 | walked to the harbor. There was a clock on a wooden table. David stopped to loo |
| lstm | T=0.8, top-k=10 | 6.1% | 172 | walked to the harbor. There was a clock on a wooden table. David stopped to loo |
| transformer | Greedy | 7.1% | 169 | walked to the library. There was a key on a wooden table. Ada stopped to look a |
| transformer | T=0.8 | 7.6% | 200 | walked to the harbor. There was a key on a wooden table. Clara stopped to look |
| transformer | T=0.8, top-k=10 | 7.6% | 200 | walked to the harbor. There was a key on a wooden table. Clara stopped to look |

### Emma samples

Prompt: `Emma looked at `. Split hashes:

- train: `ec2571dbea45dc519e2329b22c037eafa840715f5da3e4e4ab0ef7838bc8dc71`
- validation: `df6a067b26489614ce9015a4b1f5a68577d3c6e337fda4d31309ff1ae5f1fd6f`
- test: `32262a5ec50b50bc37f653c589f2a17d620cb92c94f4ae8521bb8e37550cba28`

| Model | Decoding | Repeated 4-grams | Longest exact training fragment | First 80 generated characters |
|---|---|---:|---:|---|
| lstm | Greedy | 98.0% | 8 | the the the the the the the the the the the the the the the the the the the the |
| lstm | T=0.8 | 6.1% | 12 | mapt sase bleed wou may pirnt, amexrion the I somen, noust to Jating, had mation |
| lstm | T=0.8, top-k=10 | 13.7% | 11 | mart sase bleed wous woup beed ame and thing a not ane her to saling, had mation |
| transformer | Greedy | 91.9% | 10 | and the the the the there the the to to the the the the the the the the the the |
| transformer | T=0.8 | 1.5% | 9 | mapt sa ale, atine I wof in, fary ary fed, t a be an n hetorey adind, had mpiton |
| transformer | T=0.8, top-k=10 | 8.6% | 10 | man iss of the the a wof in, fary arin on, t a bofoune hetere s tind, hed mpiton |

Possible follow-ups after the first run:

- Match approximate parameter counts with hidden/dim/layers; report actual counts.
- Repeat seeds 42, 43, 44 to separate a trend from one optimization run.
- Change context to 128 for BOTH models in fresh run directories.
- Test longer documents, source-group splits and genuine out-of-domain prompts.
- Investigate subword tokenization only after the character baseline is understood.

No trained model in this package is a factual assistant. Character likelihood,
readable spelling and repeating a template are distinct from reliable reasoning.
