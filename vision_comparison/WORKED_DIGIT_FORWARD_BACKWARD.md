# Worked example: recognizing 7 with CNN and Transformer

![Held-out printed digit 7](worked-digit-7.png)

Like the [5 + 8 walkthrough](../docs/WORKED_FORWARD_BACKWARD_AND_MODULAR_MATH.md),
this example follows data through the model, loss, and gradient. Here we use
measured values from a repeat of the V1 run. The same image went through both
selected checkpoints in evaluation mode. The test image is at index 280
(zero-based) in the default test split, the first digit-7 sample rendered
with the held-out URW Bookman font. The preview enlarges the original 28 × 28
pixels without smoothing. Values below are rounded.

## 1. Input pixels

The grayscale tensor has shape `[1, 1, 28, 28]`. A pixel value of 0 is
background, 1 is full intensity, and values in between include antialiasing.
The correct label is the integer 7. Both models receive exactly these pixels.

## 2. CNN forward pass

Take channel 0 at output row 10, column 14 of the first convolution, with
zero-based indices. The input window covers rows 9–11 and columns 13–15:

```text
Pixels                  Learned kernel
[0.9255, 0.9725, 0.8275]  [0.4062, 0.4342, 0.0593]
[0.3569, 0.4235, 0.5098]  [0.4590, 0.1103, 0.2244]
[0.0000, 0.0157, 0.1843]  [0.0102, 0.3818, 0.4369]
```

Multiply corresponding entries, sum all nine terms, and add the bias
`0.000630`. The resulting activation is `1.259315`.
ReLU keeps this particular positive response. Max pooling takes the maximum
of the four responses in the containing 2 × 2 window. This cell contributes
to that comparison. The first convolution produces 16 full-size maps, and
two rounds of pooling reduce the grid to 7 × 7. The final feature grid has
32 channels. Flatten the 1,568 values and apply the classifier.

## 3. Transformer forward pass

Unfold the same image into 49 patches. Patch 17 has its upper-left pixel at
row 8, column 12. Its 16 pixels in row order are:

```text
[0.2784, 0.1333, 0.0000, 0.0000]
[0.8471, 0.9255, 0.9725, 0.8275]
[0.3176, 0.3569, 0.4235, 0.5098]
[0.0000, 0.0000, 0.0157, 0.1843]
```

A shared projection maps the 16 values to 32. Add the learned position vector,
then apply the first block's LayerNorm and Q/K/V projections. For head 0,
consider query patch 17 and key patch 24 (row 12, column 12):

```text
q₁₇ = [0.7467, 0.6776, -0.1931, 1.3696, 1.1400, 0.1055, -0.2244, 0.9921]
k₂₄ = [0.6247, 0.5855, -2.1556, 0.4079, 1.1538, 0.2172, 1.3801, -0.1899]
```

Their dot product divided by √8 is `0.946829`. Softmax over all
49 key scores for query 17 gives key 24 weight `0.067662`.
Its first value coordinate is `0.499455`, so it contributes about
`0.033794` to the first coordinate of the mixture at
query 17. Summing contributions from all 49 patches gives
`-0.154529`. Other key patches can contribute negative values.

Repeat across all queries and heads. Concatenate the four head outputs,
project to width 32, add the residual, and apply the position-wise FFN with
its own residual. After the second block, normalize and average all 49
vectors. The linear head turns the pooled width-32 vector into ten logits.

## 4. Logits and loss

| Quantity | CNN | Transformer |
|---|---:|---:|
| Logit for digit 2 | 8.8524 | 3.2283 |
| Logit for digit 7 | 11.8126 | 3.9904 |
| Softmax for digit 7, across all ten classes | 0.950733 | 0.653432 |
| Predicted digit | 7 | 7 |
| Cross-entropy, negative log of the digit-7 probability | 0.050522 | 0.425517 |

Both models recognize this image. The CNN assigned more of its output
probability mass to the correct class. Its loss is therefore lower on this
example. The attention softmax above normalizes over **patches**. This output
softmax normalizes over **digit classes**.

## 5. Backward pass on this example

For one example, the gradient at each output logit is its predicted
probability minus the one-hot target. Since each classifier bias adds
directly to its logit, its gradient is the same. Autograd gave:

| Bias coordinate | CNN gradient | Transformer gradient |
|---|---:|---:|
| Digit 7 | -0.049267 | -0.346568 |
| Digit 2 | 0.049252 | 0.304951 |

A gradient-descent update on these biases alone would raise the correct
class score and lower the competing digit-2 score. The full backward pass
also reaches the earlier features. In the CNN, max pooling routes each
gradient to the selected cell, and every window that used a shared filter
can contribute to its gradient. In the Transformer, the final mean sends a
gradient to each patch, then attention sends gradients through the value
mixture and through the query/key scores. The test example was used only
to inspect gradients. No optimizer step was taken on it. Training in
[run.py](run.py) uses AdamW with batches from the training split.

For tensor shapes and receptive fields, return to
[the architecture guide](CNN_VS_TRANSFORMER_ARCHITECTURE.md).
