# CNN versus Transformer: from pixels to a digit

Both classifiers in [run.py](run.py) receive the same grayscale tensor
`[B, 1, 28, 28]` and return ten logits per image. Cross-entropy trains the
digit classifier. At inference, argmax chooses one digit in one forward
pass. Compare this with the [text Transformer](../text_generation/docs/ARCHITECTURE.md),
which repeatedly predicts the next token.

```mermaid
flowchart TD
    I["Grayscale image: 1 × 28 × 28"]
    I --> C["CNN: overlapping 3 × 3 filters"]
    I --> P["Transformer: 49 patches of 4 × 4 pixels"]
    C --> L["ReLU, pooling and deeper filters"]
    P --> T["Linear projection, positions and two attention blocks"]
    L --> F["Flatten 32 × 7 × 7 features"]
    T --> M["Average 49 contextual vectors"]
    F --> H["Separate linear heads: ten logits each"]
    M --> H
```

| Stage | CNN | Patch Transformer |
|---|---|---|
| First representation | 16 feature maps of size 28 × 28 | 49 vectors, each projected from 16 pixels to width 32 |
| Spatial structure | Feature-map coordinates retain the 2D grid | A learned position vector is added to each patch token |
| Interaction | An output cell receives a local 3 × 3 neighborhood. Deeper layers combine responses from larger regions | For each image, each of four heads forms a 49 × 49 attention matrix. Any query patch can read any key patch |
| Before the head | 32 × 7 × 7 becomes 1,568 values | 49 × 32 becomes 32 values by averaging across patches |

## CNN: shared local filters

A filter applies the same weights across all positions. For one output at one
position, multiply the pixels in its window by the filter weights, sum, and add
the bias. ReLU clamps negative responses to zero. Max pooling retains the
largest response in each 2 × 2 window. Starting from a single pixel, the maximum
theoretical receptive field grows to 3, 4, 8, 10, and 18 pixels per side through
conv, pool, conv, pool, conv. At image borders some of that field falls into
padding. The flattened classification head can combine signals from the whole
final grid and has separate weights for different spatial locations.

## Transformer: input-dependent patch mixing

The model flattens each patch in row order and scans patches left to right,
top to bottom. Patch index `i` maps to the image origin
`(4 * (i // 7), 4 * (i % 7))`. The same linear projection reads every patch.
The two project [Transformer blocks](../text_generation/transformer.py) use
pre-LayerNorm, residual connections and a position-wise FFN.

Within a head, each 32-dimensional token contributes query, key and value
vectors of width 8. The scaled query–key dot products are normalized across
the 49 keys for each query. Multiplying the resulting weights by the value
matrix returns mixtures of features. Because this is classification,
attention reads both earlier and later patches. The FFN then transforms each
patch representation independently. A final normalization and mean across
patches produce the input to the head.

See [the worked example](WORKED_DIGIT_FORWARD_BACKWARD.md) for a trace from
an actual test image and [the experiment README](README.md) for reproduction.
