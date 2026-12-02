# L3: Reading the intent classifier results

Each run saves a `metrics.json` report. The numbers below come from the two
local runs with seed 42 and the same 27 training, 9 validation, and 18 test
examples.

| Model | Selected epoch | Validation accuracy | Test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
| Custom Transformer | 23 | 7/9 | 15/18 (83.3%) | 0.831 |
| Standard PyTorch encoder | 16 | 7/9 | 13/18 (72.2%) | 0.724 |

Training learns weights on the training set. The checkpoint is selected by
the **lowest validation cross-entropy**, which uses the scores of the correct
labels. Validation accuracy counts only which label comes first, so two epochs
can have the same accuracy and different losses. The test set evaluates the
selected checkpoint. Here the difference is two tickets on one small split.

## Read the confusion matrix

Use the order in the JSON `labels` array for both axes. **Rows are actual
labels. Columns are predicted labels.** Here is the PyTorch test matrix.

| Actual ↓ / Predicted → | login | payment | cancellation |
|---|---:|---:|---:|
| login | 3 | 0 | 3 |
| payment | 0 | 4 | 2 |
| cancellation | 0 | 0 | 6 |

The top-right 3 means three actual login tickets were predicted as cancellation.
Read along a row to see where a class's tickets went. Read down a column to
see what was assigned to a predicted class. The diagonal counts correct tickets,
so accuracy is `(3 + 4 + 6) / 18 = 72.2%`.

For **cancellation** in this matrix:

| Metric | Question | Calculation |
|---|---|---|
| Precision | Of the tickets predicted as cancellation, how many were correct? | `6 / (3 + 2 + 6) = 54.5%` |
| Recall | Of the actual cancellation tickets, how many were found? | `6 / (0 + 0 + 6) = 100%` |
| F1 | What is the harmonic mean of precision and recall? | `2 × 6 / (11 + 6) = 0.706` |

Macro F1 is the unweighted mean of the three class F1 scores. For this run
it is approximately `(0.667 + 0.800 + 0.706) / 3 = 0.724`.
Use the JSON `errors` list to connect off-diagonal counts to actual messages.

In the custom model, all six login tickets were found, but two cancellation
tickets were assigned to login. This gives login 100% recall and 75%
precision. The improvement in overall accuracy can coexist with a lower
recall for cancellation (4/6 instead of 6/6).

## Read the softmax scores

For `I opened a ticket yesterday.`, the PyTorch encoder gives:

| Label | Softmax score |
|---|---:|
| login | 2.95% |
| payment | 11.38% |
| cancellation | 85.66% |

The classification head produces three raw scores, called logits. Softmax
takes the exponential of each logit and divides by the sum of all three
exponentials. The scores sum to 1 before rounding. Taking the largest score
gives the predicted label, here `cancellation`.

The ticket only says that one was opened yesterday. It gives no reason for
opening it. The model distributes its score across the three available labels
because its head has exactly three outputs. **85.66% expresses the model’s
relative preference among those labels.** To interpret a score near 86% as an
86% empirical success rate, you would need to check calibration on a suitable
set of labeled examples. This run does not estimate calibration, and its
training labels do not include an unknown or out-of-scope class.

The custom model gives about 49.59% to cancellation on the same sentence.
It still selects cancellation, because that is its largest score. A confidence
threshold of 0.80 would abstain on the custom prediction and accept the
PyTorch prediction. This example shows why testing a threshold requires
out-of-scope examples as well as ordinary tickets.

The `unscored_probes` section contains ambiguous and out-of-scope phrases.
For example, “Please cancel my plan and refund the last charge” mentions two
intents. These probes illustrate behavior and do not enter accuracy, macro
F1, or the confusion matrix.
