# L4: Fine-tuning BERT Tiny

This experiment adapts the pretrained English encoder
[prajjwal1/bert-tiny](https://huggingface.co/prajjwal1/bert-tiny), whose model
card lists the MIT license. It uses two encoder layers, width 128, and a
WordPiece vocabulary. The checkpoint supplies the encoder weights. A fresh
three-label head is initialized for this task, and training updates the head
and encoder together. The random control uses the same BERT architecture,
tokenizer, learning rate, and update budget with randomly initialized weights.

## Run on CPU

From the repository root, activate the virtual environment and use fresh output
directories. The first run downloads the pinned checkpoint from Hugging Face.

```bash
source .venv/bin/activate
python -m pip install -r intent_classification/requirements-l4.txt
python intent_classification/train_pretrained.py --out runs/intent-l4-bert
python intent_classification/train_pretrained.py --init random --out runs/intent-l4-random
```

If the Hub client cannot download the model, download the pinned files directly
and pass the local directory with `--model data/bert-tiny` to both commands.

```bash
mkdir -p data/bert-tiny
revision=6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837
for file in config.json vocab.txt pytorch_model.bin; do
  curl -fL "https://huggingface.co/prajjwal1/bert-tiny/resolve/${revision}/${file}" \
    -o "data/bert-tiny/${file}" || break
done
```

Each run writes the selected model, tokenizer, and `metrics.json`. Read the
matrix and the unscored probes as described in [Reading results](READING_RESULTS.md).

## Results

All runs use the L3 split of 27 train, 9 validation, and 18 test tickets.
BERT runs use seed 42, AdamW at 5e-5, and 40 full-batch updates. Checkpoint
selection uses validation cross-entropy. The test tickets are evaluated after
selection. Both BERT runs selected epoch 40.

| Model | Parameters | Test correct | Macro F1 |
|---|---:|---:|---:|
| L3 custom Transformer | 13,859 | 15/18 | 0.831 |
| L3 standard PyTorch encoder | 13,795 | 13/18 | 0.724 |
| L4 pretrained BERT Tiny | 4,386,307 | 16/18 | 0.882 |
| L4 random BERT control | 4,386,307 | 6/18 | 0.167 |

The pretrained model found all six login and all six cancellation tickets.
It correctly classified four of six payment tickets and missed two refund
requests. The random control predicted payment for all 18 tickets.
The pretrained result is one ticket better than the custom L3 encoder.
L3 and L4 differ in architecture, tokenizer, and training settings. The matched
BERT control compares initializations under a single fixed fine-tuning budget.

Both BERT runs used the full 27 tickets and took roughly 2.5 seconds of CPU
training each in this environment, excluding download, loading and evaluation.
The experiment does not estimate how many labels each model needs. A
learning-curve experiment with several seeds and training subset sizes would
address label efficiency. The historical cost of pretraining sits outside this
measurement.
