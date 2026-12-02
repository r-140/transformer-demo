# Byte Pair Encoding (BPE)

**Byte Pair Encoding** builds longer tokens by repeatedly merging adjacent
pairs. In this lab, the starting units are the 256 possible byte values.
The text is first encoded as UTF-8, so a Unicode character can start out
as multiple bytes. For example, Polish `ł` starts as `C5 82` in hexadecimal.

## Train the tokenizer by hand

Use the training text `low low lower`. Our lightweight pretokenizer splits it
into the pieces `low`, `␠low`, and `␠lower`, where `␠` represents a space.
A leading space can join the following word. Pairs are counted inside pieces.

| Step | Most frequent adjacent pair | Count | Pieces after the merge |
|---|---|---:|---|
| Start | — | — | `[l,o,w]`, `[␠,l,o,w]`, `[␠,l,o,w,e,r]` |
| 1 | `(l,o)` | 3 | `[lo,w]`, `[␠,lo,w]`, `[␠,lo,w,e,r]` |
| 2 | `(lo,w)` | 3 | `[low]`, `[␠,low]`, `[␠,low,e,r]` |
| 3 | `(␠,low)` | 2 | `[low]`, `[␠low]`, `[␠low,e,r]` |

In step 1, `(o,w)` also occurs three times. Our implementation breaks ties
by ascending token IDs, so `(l,o)` comes first. Each merge creates one new
token, replaces non-overlapping appearances of the chosen pair, and changes
the counts used in the next step.

## Encode and decode new text

To encode `lower low`, start from bytes again and replay the learned rules in
their original order. The result is `[low, e, r, ␠low]`. Encoding this new
text reuses the merge list without collecting new frequencies.

Decoding concatenates the byte sequences behind the token IDs and decodes
the result as UTF-8. Individual tokens may contain partial UTF-8 sequences.
The complete token sequence preserves the input, including a character absent
from the training corpus, because all base bytes remain available.

## Connect it to the experiment

- [compare_tokenizers.py](../compare_tokenizers.py) calls `pieces()` to
  pretokenize, `ByteBPE.fit()` to learn the rules from the training split,
  and `encode()` and `decode()` to apply them and check the round trip.
- With `--merges 128` and all 128 merges performed, the byte vocabulary has
  `256 + 128 = 384` entries. The vocabulary and merge order depend on the
  training corpus. The merge budget can stop early when no pair occurs twice.
- With `--context 64` the report counts how many complete Unicode characters
  the first 64 tokens cover. This measures text coverage at a fixed token budget.
  Comparing language models trained on different vocabularies also requires
  a common unit, such as bits per character over the same text.

For runnable commands, the *Emma* results and the English–Polish comparison,
see [L2: characters versus byte BPE](SUBWORD_TOKENIZATION.md).
