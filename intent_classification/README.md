# L3: short-text intent classification

Classify a support ticket as login, payment, or cancellation. The TSV contains
54 authored examples. Scenario groups are disjoint across the 27/9/18
train/validation/test split. Related words and broad intents can recur.

```bash
source .venv/bin/activate
python intent_classification/train.py --out runs/intent-l3
```

The script uses PyTorch and CPU. Use a new output directory for another run.
Outputs are `best.pt` and `metrics.json`. Checkpoint selection uses validation
cross-entropy. The report includes precision, recall and F1 per class, a
confusion matrix, misclassified tickets and three unscored probes.

The vocabulary comes from train. The classifier reuses the project’s
[pre-LN Transformer block](../text_generation/transformer.py). Read
`Attention.forward` to follow Q/K/V projections, scaled dot products,
softmax, and the weighted sum of values. `Block.forward` adds the residual
connections and the feed-forward layer. The classifier uses four heads,
width 32, and a feed-forward width of 64.

With `causal=False`, each real token can attend to real tokens on both sides.
The padding mask sets padded key columns to negative infinity before softmax.
After the block and final LayerNorm, masked mean pooling produces one vector
per ticket. A linear head maps it to three logits. In L1 the causal model
scored next tokens at each position. Here one read scores labels for a whole
ticket.

## Baseline

With seed 42, validation selected epoch 23. Test accuracy was 15/18 (83.3%)
and macro F1 was 0.831. Matrix rows are expected labels and columns are predictions.

| Expected | Login | Payment | Cancellation |
|---|---:|---:|---:|
| Login | 6 | 0 | 0 |
| Payment | 0 | 5 | 1 |
| Cancellation | 2 | 0 | 4 |

The earlier PyTorch encoder baseline reached 13/18 and macro F1 0.724.
The custom block also changes normalization, activation, and initialization.
The two scores provide historical context for one small split and seed.
Use the custom baseline for the L4 comparison. Previous encoder checkpoints
have a different layout. Use a fresh run directory to train this version.

## Standard PyTorch encoder

[train_pytorch.py](train_pytorch.py) shows how to build the same kind of
classifier with `nn.TransformerEncoderLayer` and `nn.TransformerEncoder`,
as you might do in an application. Both scripts share the data loader,
training loop, checkpoint selection, and metrics. The implementations
differ in normalization, activation, and initialization.

```bash
python intent_classification/train.py --out runs/intent-l3-custom
python intent_classification/train_pytorch.py --out runs/intent-l3-pytorch
```

Each script needs its own fresh output directory and produces a checkpoint
for its own architecture.

See [Reading the L3 results](READING_RESULTS.md) for a worked confusion matrix
and an explanation of the softmax scores on ambiguous tickets.

See [L4: Fine-tuning BERT Tiny](L4_PRETRAINED.md) for the next experiment.
