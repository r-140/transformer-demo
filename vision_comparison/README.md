# V1: How a CNN and a Transformer read pixels

Both models receive the same grayscale 28 × 28 image and predict one of ten
digits. The experiment isolates a small image-classification task and keeps
formula recognition outside its scope.

| Stage | CNN | Patch Transformer |
|---|---|---|
| Input | `[batch, 1, 28, 28]` | Same pixels |
| First interaction | A shared 3 × 3 kernel reads overlapping local neighborhoods | Split into 49 non-overlapping 4 × 4 patches and project each 16-pixel vector to width 32 |
| Spatial information | Feature maps preserve the grid. Pooling reduces it from 28 × 28 to 14 × 14 to 7 × 7 | Add a learned vector for each of the 49 patch positions |
| Wider context | Stacked convolutions and pooling grow the receptive field | Bidirectional self-attention lets every patch attend to every other patch in the first block |
| Class scores | Flatten 32 × 7 × 7 features and apply a linear head | Average the 49 contextual patch vectors and apply a linear head |

Imagine an image of **7**. The first CNN layer can respond to a short segment of the
top bar or the diagonal. Later layers can combine those responses across a
larger region. In the Transformer, patches containing the two strokes can
exchange information directly through attention. These are possible paths
through the architecture. The experiment measures predictions and does not
assign semantic roles to learned filters or heads.

See [run.py](run.py) for patch extraction and the CNN, and
[transformer.py](../text_generation/transformer.py) for Q/K/V, softmax, and
weighted value aggregation in the reused project block. For one image each
head forms a 49 × 49 attention matrix. Its rows are query patch positions and
its columns are key patch positions.

## Reproduce

From the repository root on Ubuntu:

```bash
sudo apt install fonts-urw-base35
source .venv/bin/activate
python -m pip install torch Pillow
python vision_comparison/run.py --out runs/vision-v1/metrics.json
```

With a different font installation, point `--font-dir` at the directory
containing the same URW font files. Use a fresh output filename for each run.

The default fixture has 1,600 training, 400 validation, and 800 test images.
Each digit/font pair has 40 samples with seeded size, position, and rotation.
The font families are disjoint between splits. Both models receive identical
rendered images, number of updates, shuffled batch order, and optimizer
settings. Selection uses minimum validation cross-entropy, followed by
evaluation on the two held-out test families. The JSON contains per-font
accuracy, a confusion matrix, validation history, and CPU time including
validation. Font hashes document the exact source files.

The comparison uses small models of roughly similar size. Architecture, readout
and other design choices differ, and a single synthetic dataset and seed do
not determine which architecture is generally better for vision.

## Reference run

Seed 42, 15 epochs on CPU.

| Model | Parameters | Selected epoch | Test accuracy | Bookman | Gothic | Train + validation |
|---|---:|---:|---:|---:|---:|---:|
| cnn | 29,738 | 14 | 89.00% | 91.00% | 87.00% | 6.2 s |
| transformer | 27,914 | 15 | 64.88% | 65.50% | 64.25% | 11.6 s |

## Walkthroughs

- [CNN versus Transformer architecture](CNN_VS_TRANSFORMER_ARCHITECTURE.md)
- [Worked digit 7: forward pass, loss, and gradients](WORKED_DIGIT_FORWARD_BACKWARD.md)
