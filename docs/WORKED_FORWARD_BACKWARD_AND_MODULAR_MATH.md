# Worked examples: 5 + 8 through an FFN and Transformer, then modular differentiation

This guide follows concrete data through forward computation, loss and parameter
updates. The numerical FFN and token-based Transformer examples for5+8 are
**teaching examples**, not measurements from trained checkpoints. The existing
architecture_comparison lab runs transpose, not addition. The modular section
maps to actual modular_math contracts and orchestration.

All vectors, weights, logits and attention values explicitly called illustrative
are chosen for explanation. They must not be mistaken for inspected activations
or evidence that a particular hidden layer learned a named mathematical step.

## 1. One task, two interfaces

We want5+8=13, but choose different representations:

| System | Input | Output | Training target |
|---|---|---|---|
| Numeric FFN | [0.5,0.8] | One real estimate, later multiplied by10 |1.3|
| Causal Transformer | BOS ADD 5 SEP 8 SEP | Digit tokens1,3 and EOS | [1,3,EOS] |

Scaling by10 is only for this example. The transpose comparison scales digits
by9. Numerical output versus token generation is an interface decision, not an
inherent restriction: an FFN can use embeddings and a Transformer can have a
numeric prediction head.

## 2. FFN input: the vector already contains the numbers

$$x=\begin{pmatrix}0.5\\0.8\end{pmatrix},\qquad y=1.3.$$

There is no embedding lookup here. Coordinate1 is the first operand and
coordinate2 is the second. An input layer is simply this interface; it need not
perform any transformation itself.

The following toy diagram has one hidden layer of four neurons. The actual
comparison FFN has two hidden layers and GELU; we use one layer and ReLU here
so every intermediate value is easy to calculate.

```mermaid
flowchart TD
    A["x1 = 0.5"] --> H1["h1 = ReLU(x1) = 0.5"]
    B["x2 = 0.8"] --> H1
    A --> H2["h2 = ReLU(x2) = 0.8"]
    B --> H2
    A --> H3["h3 = ReLU(x1 + x2) = 1.3"]
    B --> H3
    A --> H4["h4 = ReLU(x1 - x2) = 0"]
    B --> H4
    H1 --> Y["Output: weighted sum plus bias"]
    H2 --> Y
    H3 --> Y
    H4 --> Y
```

Arrows show possible dense connections. Some have weight0 in this engineered
example. Learned neural connectivity does not mean every weight must be nonzero.

## 3. FFN hidden layer: affine transformation and activation

Choose:

$$W=\begin{pmatrix}1&0\\0&1\\1&1\\1&-1\end{pmatrix},\quad b=0.$$

Then:

$$z=Wx+b=\begin{pmatrix}0.5\\0.8\\1.3\\-0.3\end{pmatrix}.$$

Apply ReLU coordinate-wise:

$$h=\max(0,z)=\begin{pmatrix}0.5\\0.8\\1.3\\0\end{pmatrix}.$$

A hidden neuron computes a weighted combination, adds its bias, then applies the
activation. The four entries are learned features, not four output answers.
With the actual GELU activation the values would differ; it is not a hard
negative-value cutoff. With a second hidden layer the same pattern repeats:
new affine combinations of h followed by another activation.

## 4. FFN output layer

With output weights w=[0.4,0.4,0.6,0] and output bias0:

$$\hat y=w^Th=0.4(0.5)+0.4(0.8)+0.6(1.3)=1.3.$$

Undo scaling:10 times1.3=13. There is no output activation required for an
unconstrained scalar regression head.

The weights were chosen to demonstrate a possible representation. Training
does not tell neuron3 to add, and many different weight configurations could
fit the task. Addition itself needs no hidden layer: weights[1,1] already give
an exact linear mapping. We retain the hidden layer to illustrate the mechanics.

## 5. FFN backward pass with actual derivative numbers

Suppose the output weights instead are:

$$w=(0.4,0.4,34/65,0),\qquad b_{out}=0.$$

The same h now gives normalized prediction1.2, or raw answer12. Using half squared
error for simple derivatives:

$$L=\tfrac12(\hat y-y)^2=\tfrac12(1.2-1.3)^2=0.005.$$

The output derivative is:

$$\delta=\frac{\partial L}{\partial\hat y}=\hat y-y=-0.1.$$

For the last layer:

$$\frac{\partial L}{\partial w}=\delta h=(-0.05,-0.08,-0.13,0),\qquad
\frac{\partial L}{\partial b_{out}}=-0.1.$$

For ordinary SGD with learning rate0.01, output weight updates are:

$$\Delta w=(0.0005,0.0008,0.0013,0),\qquad\Delta b_{out}=0.001.$$

If only this last layer were changed, its prediction would increase by0.00358
normalized units. During actual full-network training the hidden weights also
change, so this is not the complete resulting prediction update.

The hidden-layer error follows the chain rule:

$$\delta_h=\delta w,\qquad
\delta_z=\delta_h\odot\mathbf1[z>0],$$
$$\frac{\partial L}{\partial W}=\delta_zx^T,\qquad
\frac{\partial L}{\partial b}=\delta_z.$$

For hidden neuron1, delta_z=-0.04, so its two input-weight derivatives are
[-0.02,-0.032]. Neuron4's ReLU input is negative, so its local activation
derivative is0 for this example. Other data can activate it.

A deeper FFN repeats this backpropagation through every affine layer and
activation. Our actual numeric comparison uses mean squared error, not half
squared error; that introduces the corresponding averaging/factor2. The
chain-rule mechanism is unchanged.

## 6. Transformer input: token IDs are not numerical values

Use the arithmetic lab's symbolic format:

```text
Prompt: BOS ADD 5 SEP 8 SEP
Target: 1 3 EOS
```

In that lab's vocabulary BOS=10, ADD=16, SEP=11 and EOS=12:

```python
prompt_ids = [10,16,5,11,8,11]
answer_ids = [1,3,12]
input_ids  = [10,16,5,11,8,11,1,3]
labels     = [-100,-100,-100,-100,-100,1,3,12]
```

IDs are vocabulary-specific. modular_math uses another vocabulary, where these
same integer IDs have different meanings. Never transfer ID interpretations
between labs without their vocabulary tables.

The target aligned with the final prompt SEP is the first answer digit1.
-100 excludes prompt predictions from the loss; it is not an input token.

| Input position | Available token at that position | Label |
|---:|---|---|
|0|BOS|ignored|
|1|ADD|ignored|
|2|5|ignored|
|3|SEP|ignored|
|4|8|ignored|
|5|SEP|1|
|6|1|3|
|7|3|EOS|

Training processes all eight positions together, but the causal mask prevents
reading positions to the right. Thus a position cannot inspect its own future
answer token just because that token is present elsewhere in the training tensor.

## 7. Token and position embeddings

`nn.Embedding(vocab,dim)` creates a trainable lookup table at initialization.
`self.token(ids)` performs the lookup during forward. With teaching widthD4:

```text
Token embedding for8:  [ 0.80, -0.40,  0.20, 0.00]
Position vector at4:   [ 0.05,  0.10, -0.10, 0.05]
Initial state:         [ 0.85, -0.30,  0.10, 0.05]
```

These numbers are invented. Their coordinates do not inherently mean magnitude,
units or carry. The six prompt tokens become a6×4 matrix. The real model usually
uses D64, producing6×64 states before any answer tokens are appended.

## 8. One pre-LN Transformer block, in execution order

```mermaid
flowchart TD
    X["Token states X"] --> L1["LayerNorm 1"]
    L1 --> A["Masked multi-head attention"]
    A --> D1["Dropout"]
    D1 --> R1["Add original X"]
    X --> R1
    R1 --> L2["LayerNorm 2"]
    L2 --> F["Position-wise FFN"]
    F --> D2["Dropout"]
    D2 --> R2["Add pre-FFN state"]
    R1 --> R2
    R2 --> Y["States for next block"]
```

### 8.1 LayerNorm1

For each position separately, normalize its D features, then apply learned scale
and offset:

$$\mathrm{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\varepsilon}}+\beta.$$

For the illustrative state[0.85,-0.30,0.10,0.05], mean0.175 and variance0.175625.
Ignoring tiny epsilon, with gamma1/beta0 this gives approximately:

```text
[1.61,-1.13,-0.18,-0.30]
```

LayerNorm does not add5 and8. It controls feature statistics. It does not mix
examples in a batch, and normalizes all D features of a token before head splitting.

#### What does a change of scale mean?

Scale means the typical magnitude of the numbers in a token's feature vector.
It does not necessarily mean a numerical anomaly such as NaN or infinity.
Ordinary learned transformations and residual additions can change this magnitude.

For a deliberately simple example, take one token state:

$$x=[1,-1,2,-2].$$

Suppose a sublayer produces an update equivalent to multiplying it by three
(for illustration, an affine map with W=3I and zero bias). After the residual
addition:

$$u=3x=[3,-3,6,-6],$$
$$x_{\mathrm{next}}=x+u=[4,-4,8,-8].$$

The numbers are valid, but their magnitude has grown fourfold. Real sublayers
can change individual coordinates and the mean as well; they need not simply
multiply a vector. Repeated blocks can amplify or shrink activations. This is
an illustration of scale changes, not a claim that our trained blocks implement
W=3I or that all blocks amplify their inputs.

#### Why does scale matter for attention?

Attention uses dot products, so increasing both queries and keys by a factor
of ten increases their dot products by a factor of one hundred. For example:

$$q=[1,0],\quad k_1=[1,0],\quad k_2=[0,1].$$

With head width two, the scores after division by the square root of two are:

$$[1/\sqrt{2},0].$$

Softmax produces approximately [0.670,0.330]. If q and both keys are multiplied
by ten, the scores become:

$$[100/\sqrt{2},0].$$

Softmax now produces approximately [1,0]. The directions and relative geometric
alignment have not changed, but the attention distribution is much sharper.
Near saturation, softmax derivatives can become very small, making learning
through these scores harder. The division by the square root of head width
addresses the effect of dimensionality; it does not cancel arbitrary growth
in query/key magnitude.

#### What LayerNorm does in this example

With learned gamma initially one and beta zero, ignoring the small epsilon,
both vectors below have the same normalized result:

```text
[1, -1, 2, -2] -> [0.632, -0.632, 1.265, -1.265]
[4, -4, 8, -8] -> [0.632, -0.632, 1.265, -1.265]
```

For the first vector, the mean is zero and the variance is 2.5. For the second,
the mean is zero and the variance is 40. Dividing by the corresponding standard
deviation removes this uniform positive scaling. This invariance is approximate
when epsilon is included.

Gamma and beta are learned per-feature vectors: the model can choose useful
scales and offsets after normalization. Consequently, LayerNorm's final output
is not required to keep zero mean and unit variance after that affine step.
It also does not guarantee bounded Q and K: their learned projections come next.

In our pre-LN block, normalization controls the input to the attention branch:

$$U=X+\mathrm{Attention}(\mathrm{LN}_1(X)).$$

The original X still travels along the residual path. Therefore LayerNorm does
not force the entire residual stream to have a fixed magnitude.

Without normalization, a small network may still learn, but training can become
more sensitive to initialization, learning rate and depth. LayerNorm helps keep
sublayer inputs at a manageable scale and supports stable optimization before
actual numerical failures such as overflow occur. It does not perform arithmetic
on the task's operands or guarantee successful training on its own.

### 8.2 Q, K and V projections

`self.qkv = nn.Linear(D,3*D)` learns three affine projections at once. They produce
queries, keys and values. Our code splits each into H heads. For D64/H4,
head width is16. For our illustrative D4/H2, it is2.

| Tensor at prompt length6 | Shape, omitting batch |
|---|---|
| Input states |6×4|
| Combined QKV |6×12|
| Q, K or V per head |6×2|
| Scores per head |6×6|

A query describes what features a position seeks; keys allow matching positions;
values provide information to mix. These are analogies, not manually assigned
semantic fields.

#### Are Q, K and V architectural components or three parameters?

Q, K and V are standard components of the attention mechanism. They are not
three scalar parameters. Each projection has a learned weight matrix and, in
our implementation, a bias vector. For a single token state written as a column:

$$q_i=W_Qx_i+b_Q,\qquad k_i=W_Kx_i+b_K,\qquad v_i=W_Vx_i+b_V.$$

In self-attention, all three come from the same sequence of states, but use
different learned transformations. In this pre-LN block, x_i here means the
normalized state passed into attention, not the original token ID. In later
blocks it already contains information gathered by earlier blocks.

The combined implementation is equivalent to three independent linear layers:

```python
# Combined implementation: input (..., D), output (..., 3 * D).
self.qkv = nn.Linear(D, 3 * D)
q, k, v = self.qkv(x).chunk(3, dim=-1)

# Equivalent parameterization with separate layers:
self.q_proj = nn.Linear(D, D)
self.k_proj = nn.Linear(D, D)
self.v_proj = nn.Linear(D, D)
q = self.q_proj(x)
k = self.k_proj(x)
v = self.v_proj(x)
```

These are alternative implementations, not consecutive steps to run together.
For D=64, the combined layer has a 192-by-64 weight matrix and 192 biases:
12,480 learned scalar parameters. Splitting its output into Q, K and V does
not make their projection weights identical. Each block owns its own weights;
the same projection weights are reused across token positions within that block.

#### What each projection controls

| Component | Role in computation | Effect of changing it while holding the others fixed |
|---|---|---|
| Query at position i | Compared with keys of allowed positions | Changes which positions the receiving position i attends to |
| Key at position j | Compared with queries of receiving positions | Changes how strongly position j attracts attention from those positions |
| Value at position j | Supplies the feature vector multiplied by the attention weight | Changes the information delivered from j, without changing the attention weights in that computation |

A token has all three roles simultaneously: its query helps it receive
information, its key helps other positions select it, and its value supplies
information when selected. A causal mask still forbids access to future tokens,
regardless of how well a query and key match.

Q and K determine **where information comes from**. V determines **what
information is mixed**. These are useful descriptions of the computation, not
fixed semantic labels for vector coordinates. The model is not explicitly told
that one coordinate means "operand" or "operation".

#### Small numerical example: selecting and mixing information

Consider one receiving position and two allowed source positions in one head.
The following vectors are invented for illustration:

$$q=[1,0],\quad k_1=[2,0],\quad k_2=[0,2].$$

The scores and attention weights are:

$$s=[2/\sqrt{2},0],\qquad a=\mathrm{softmax}(s)\approx[0.804,0.196].$$

Let the source values be:

$$v_1=[10,0],\qquad v_2=[0,20].$$

The head output at the receiving position is:

$$z=0.804v_1+0.196v_2\approx[8.04,3.92].$$

Now change only the query to [0,1]. The attention weights exchange places,
becoming approximately [0.196,0.804], and the output becomes [1.96,16.08].
The source values did not change; the receiver selected a different mixture.
Changing a key can similarly change the selection weights.

Instead keep the original query and keys, but change v_1 from [10,0] to [100,0].
The weights remain [0.804,0.196], while the output becomes approximately
[80.4,3.92]. Selection stayed the same; the delivered information changed.

These examples vary intermediate vectors independently to isolate their roles.
In a real forward pass, changing a source state can change its Q, K and V
together because all three are projections of that state.

#### Why use separate projections and multiple heads?

Separate projections let the model learn a matching representation for queries
and keys, and a different representation for the content carried by values.
It need not use the same coordinates for deciding relevance and transmitting
information. Different query and key projections also allow directional
relationships: position i attending to j need not have the same score as j
attending to i, even before applying the causal mask.

Our model splits each D-dimensional Q, K and V into H heads. Each head computes
its own scores, softmax and value mixture. Thus heads can learn different
patterns of information exchange. Their outputs are concatenated and passed
through a learned output projection. We do not manually assign heads to
"find ADD", "find operand 5" or "find operand 8"; such specialization is possible
but must be investigated rather than assumed.

For the arithmetic prompt, attention can bring features of ADD and the operands
into the final SEP position, where the next-token prediction is made. Its output
is a learned feature vector, not necessarily the numerical sum. Position-wise
FFNs and further attention blocks process those features before the output head
predicts an answer digit.

During backpropagation, answer loss updates W_Q, W_K and W_V through the entire
attention computation. Q/K weights learn to produce useful selection patterns;
V weights learn to produce useful content. The Q, K, V tensors and attention
weights are activations recomputed for each input; the projection matrices and
biases are the persistent parameters updated by the optimizer.

### 8.3 Scores, causal mask and attention softmax

$$S=QK^T/\sqrt{d_k},\qquad A=\mathrm{softmax}(S+M).$$

M forbids future positions by adding negative infinity. For the last prompt SEP,
a single illustrative head might assign:

| Key position | BOS | ADD |5| SEP |8| SEP |
|---|---:|---:|---:|---:|---:|---:|
| Weight |0.02|0.18|0.30|0.03|0.42|0.05|

These weights are a separate illustrative example, not computed from the one
embedding vector above; reproducing them would also require all other states
and QKV parameters.

The output is a weighted sum of **value vectors**:

$$z_i=\sum_j A_{ij}v_j.$$

It is not0.30 times5 plus0.42 times8, and need not numerically equal13. Attention
moves useful features into the output position. Later nonlinear processing and
other blocks can use those features.

#### How attention mixes information BETWEEN positions

A position is a token's place in the sequence. Initially each position contains
its own token embedding plus positional information. For our prompt:

```text
Position:  0    1   2   3   4   5
Token:    BOS  ADD  5  SEP  8  SEP
```

Before the first attention block, the final SEP state identifies that token and
its position, but has not yet gathered information about ADD, 5 and 8. Yet the
output head at this position must predict the first answer digit. Attention
makes information from the preceding positions available there.

For every receiving position i, each head performs three steps:

1. Compare its query q_i with keys k_j at all allowed source positions.
2. Apply softmax across those source positions to obtain weights A_ij.
3. Sum the source value vectors v_j using those weights to produce z_i.

In the matrix A, row i belongs to a receiving position; column j belongs to a
source position. Softmax is applied independently to each row, so the allowed
source weights in that row sum to one. Each receiving position can obtain a
different mixture. The full head computation Z=AV computes all these mixtures
together; it does not move or reorder the original tokens.

For another deliberately simplified example, retain only three source positions
and use a value width of three (independent of the earlier D4/H2 illustration):

| Source token | Weight for final SEP | Illustrative value vector |
|---|---:|---|
| ADD | 0.2 | [1,0,0] |
| 5 | 0.3 | [0,2,0] |
| 8 | 0.5 | [0,0,4] |

Then the receiving head output is:

$$z_{\mathrm{SEP}}=0.2[1,0,0]+0.3[0,2,0]+0.5[0,0,4]=[0.2,0.6,2].$$

This vector combines information from three different positions. Its coordinates
are not prescribed fields for operation, first operand and second operand;
the example only makes the weighted sum visible. The weights and vectors are
invented, not measured from a checkpoint. In the actual model, all causally
allowed prompt positions participate, as in the six-position table above.

The mixture is not the number 13 and is not necessarily a lossless copy of all
source information. Multiple heads provide different mixtures; their merged
and projected output is added to the existing receiving state by the residual
connection. The FFN and later blocks then process the resulting features.

#### Why is communication between positions necessary?

| Component | What it combines |
|---|---|
| Position-wise FFN | Feature coordinates within one position |
| Attention | Information from different allowed positions |

The same FFN is applied independently at each position. It can transform
information already present in a token state, including context gathered by
previous attention layers, but it cannot itself read another position's state.

Imagine removing all attention communication while retaining our token/position
embeddings, position-wise FFNs, norms and residuals. The final SEP in both
prompts below would start with the same vector, because its token and position
are identical:

```text
BOS ADD 5 SEP 8 SEP
BOS ADD 2 SEP 9 SEP
```

Independent position-wise processing would keep the final SEP states identical
at inference, so an output head reading only that position could not generate
different answers for the two prompts. Attention supplies the missing dependence
on the operands and operation. This argument concerns our per-position model;
a different architecture could explicitly combine positions by another mechanism.

In causal attention, each position can read itself and positions to its left.
The final prompt SEP can therefore gather the entire condition, while being
unable to inspect future answer tokens during teacher-forced training. When
answer tokens are appended, their positions can in turn attend to the prompt
and earlier answer tokens. The mask controls which positions are accessible;
softmax determines how strongly the accessible positions contribute.

### 8.4 Merge heads and residual1

Concatenate all head outputs and apply the learned attention output projection.
Dropout randomly suppresses/scales some update features during training; it is
disabled for evaluation. Add the update to the original states:

$$U=X+\mathrm{Dropout}(\mathrm{Attention}(\mathrm{LN}_1(X))).$$

The old state survives as a direct path. This is a feature-space addition, not
the task's arithmetic addition of operands.

#### Where do attention heads come from?

A head is one independently computed attention mixture within a multi-head
attention layer. The number of heads H is an architecture setting chosen when
constructing the model; heads are not extra tokens or groups of token positions.
Training learns their projection weights, not their number.

In our D=64, H=4 configuration, the combined projection first produces
64 coordinates each for Q, K and V at every position. Each is reshaped into
four heads of width 16:

```text
Q: 64 coordinates -> 4 heads x 16 coordinates
K: 64 coordinates -> 4 heads x 16 coordinates
V: 64 coordinates -> 4 heads x 16 coordinates
```

Each head has its own slices of the learned Q/K/V projection weights. Every
head can attend to all causally allowed positions, using its own projected
features. We split the feature dimension, not the sequence into four pieces.
For batch size B and sequence length T, the typical shapes are:

| Object | Shape |
|---|---|
| Token states | B x T x 64 |
| Q, K or V before head splitting | B x T x 64 |
| Q, K or V after reshape and transpose | B x 4 x T x 16 |
| Attention weights | B x 4 x T x T |
| Weighted values per head | B x 4 x T x 16 |
| Merged head outputs | B x T x 64 |

Each head independently computes its score matrix, row-wise softmax and weighted
value sum. For the final SEP in `BOS ADD 5 SEP 8 SEP`, different heads could
emphasize operation features, operand positions or other useful relationships.
These are possible learned behaviors, not assigned duties or guaranteed findings
about our checkpoints. Heads may also learn overlapping patterns.

For each receiving position, concatenate the four 16-coordinate outputs:

```text
head 1: 16 features
head 2: 16 features
head 3: 16 features
head 4: 16 features
        -> concatenate -> 64 features
        -> learned Linear(64, 64) -> 64 features
```

Concatenation joins the vectors without averaging or summing them. The learned
output projection can then combine features from different heads. It acts within
each position; the preceding attention mixtures supplied the cross-position
information. In the formula above, Attention includes head splitting, all head
computations, merging and this output projection.

#### Where does a residual connection come from?

A residual connection is an explicit addition in the architecture. The name
describes learning an update F(X) relative to an existing state X; it is not an
arithmetic remainder, leftover tokens, prediction error or a separate tensor
that the model discovers during training.

The implementation retains the sublayer input and adds the computed update:

```python
# Schematic pre-LN block; attn includes merging and output projection.
u = x + dropout1(attn(ln1(x)))
y = u + dropout2(ffn(ln2(u)))
```

There is no trainable gate on the direct addition in our block. Parameters inside
the branches determine the updates. Input and update must have matching shapes;
our attention output projection and FFN output both return width D for this reason.

For one position with illustrative width four:

```text
Original state:      [1.0,  2.0, -1.0, 0.5]
Attention update:    [0.2, -0.3,  0.8, 0.1]
After residual add:  [1.2,  1.7, -0.2, 0.6]
```

Addition is coordinate by coordinate at the same position. The attention update
can carry information gathered from other positions, while the original state
has a direct path into the result. Retaining this path does not guarantee that
all original information is recoverable after the addition.

#### Why retain the direct path?

A sublayer can learn a useful adjustment instead of rebuilding the entire
representation. If its update is near zero, the state passes through almost
unchanged. The direct path also helps gradients propagate through deep stacks.
For U=X+F(X), viewing the tensors as flattened vectors, the Jacobian is:

$$\frac{\partial U}{\partial X}=I+\frac{\partial F}{\partial X}.$$

For an upstream loss gradient g, this gives:

$$\nabla_X L=g+J_F(X)^Tg.$$

The first contribution travels through the identity path; the second travels
through the learned branch. This supports optimization but does not guarantee
that gradients can never vanish or explode. Branch parameters still receive
gradients and learn; the shortcut does not make them irrelevant.

There are two residual additions in each of our Transformer blocks:

| Addition | Update being added | Main role of that branch |
|---|---|---|
| First: U = X + attention update | Merged, projected attention output after dropout | Exchange information between positions |
| Second: Y = U + FFN update | Position-wise FFN output after dropout | Transform features within each position |

Thus heads provide several learned mixtures of context, and residual connections
add the resulting updates to the running token states. Both are architecture
choices; training learns how to use them. Neither operation directly specifies
the task's arithmetic rule 5+8=13.

### 8.5 LayerNorm2, FFN and residual2

Normalize U, then apply the same position-wise FFN at every position:

$$f(u)=W_2\mathrm{GELU}(W_1u+b_1)+b_2.$$

Our real width is64→256→64. The FFN transforms features within each position;
attention supplies information from other positions. The second residual is:

$$Y=U+\mathrm{Dropout}(f(\mathrm{LN}_2(U))).$$

The next block receives Y. Four/eight blocks repeat these operations with
independent weights. We do not prescribe one block for carry and one for sum.

#### What are channels, features and positions?

In this context, a channel is one coordinate of a token's feature vector.
Our width D=64 means each position has 64 feature coordinates, also sometimes
called hidden dimensions. These are not attention heads, token positions or
communication channels. We use "features" here to avoid that ambiguity.

For batch size B and sequence length T, the block state has shape B x T x 64:

| Axis | Meaning |
|---|---|
| B | Independent examples in the batch |
| T | Token positions within an example |
| 64 | Feature coordinates at each position |

Each position has its own vector. Before this FFN, attention may already have
made that vector depend on several preceding tokens. A coordinate does not have
a manually assigned meaning such as "first operand" or "carry"; useful
information may be distributed across many coordinates.

#### How the FFN transforms one position

First, LayerNorm2 normalizes the 64 features of the current state U at each
position. It has its own learned scale and offset, separate from LayerNorm1.
Then the FFN processes the normalized vector through:

```text
64 features -> Linear(64, 256) -> GELU -> Linear(256, 64)
```

For a normalized input column vector n at one position:

$$h_r=\mathrm{GELU}\left(\sum_{c=1}^{64}(W_1)_{rc}n_c+(b_1)_r\right),
\qquad r=1,\ldots,256.$$

Each hidden neuron can combine all 64 input coordinates. The second linear
layer combines those 256 hidden activations into 64 output coordinates:

$$f(n)_c=\sum_{r=1}^{256}(W_2)_{cr}h_r+(b_2)_c,
\qquad c=1,\ldots,64.$$

The expansion supplies more intermediate features for nonlinear processing.
GELU makes this more expressive than a single affine transformation: without
the activation, the two linear layers would collapse into one affine map.
Returning to width 64 allows the FFN update to be added to the 64-coordinate
residual state. The hidden width 256 is our architecture choice, not a universal
requirement of Transformers.

For a small illustration of mixing coordinates, an affine transformation could
map a three-coordinate input as follows:

```text
Input:             [1, 2, 3]
Chosen combinations: [x1 + x2, x2 - x3, 2*x1 + x3]
Output:            [3, -1, 5]
```

This illustrates coordinate mixing only, not our complete GELU FFN or measured
activations. The actual network learns its combinations through training.

#### What does position-wise mean?

The exact same FFN parameters are applied independently to every position:

```python
# u: (B, T, 64); Linear operates on the last dimension.
n = ln2(u)                   # (B, T, 64)
h = gelu(linear1(n))          # (B, T, 256)
update = linear2(h)           # (B, T, 64)
y = u + dropout2(update)      # (B, T, 64)
```

No separate FFN is created for ADD, 5 or SEP. Processing a position does not
read the neighboring positions' vectors inside this sublayer. All positions
can be processed together as a tensor because their FFN computations are
independent and share weights.

| Operation | What can influence one output position directly? |
|---|---|
| Attention | Value vectors at allowed positions, selected through query/key comparisons |
| Position-wise FFN | All feature coordinates of that position's input vector |

This does not mean the FFN is unaware of context: its input already includes
context gathered by attention. At the final SEP, it can transform features
derived from ADD, 5 and 8 without directly fetching those positions again.
Subsequent attention blocks can exchange the newly transformed information.

#### What the second residual adds

The output of the FFN is an update to U, not a replacement for it. After dropout,
that update is added coordinate by coordinate to U at the same position. The
shortcut retains U itself, not its normalized version n. This mirrors the first
residual connection, with a feature transformation branch instead of an attention
branch. The next Transformer block receives these updated token states.

## 9. Final head and token-by-token generation

After all blocks, final LayerNorm plus Linear(D,vocab) produce vocabulary logits.
At the final prompt position, illustrative logits might favor digit1. Greedy
selection chooses argmax without needing output softmax. Append1, run the model
again, choose3, then EOS.

```mermaid
flowchart TD
    P["Prompt or extended prefix"] --> F["Embeddings, all blocks, final head"]
    F --> N["Choose next token"]
    N --> E{"EOS or limit?"}
    E -->|"no"| U["Append prediction"]
    U --> P
    E -->|"yes"| O["Decode answer13"]
```

Output-vocabulary softmax is different from attention softmax. One selects
probabilities across possible next symbols; the other mixes information across
allowed key positions. Our implementation recomputes the prefix without a KV
cache. A numeric output head could avoid token generation, but that would be
a different interface from the current arithmetic model.

## 10. Transformer backward pass

At training time the correct earlier answer tokens are supplied (teacher forcing).
The loss averages negative log probabilities of1,3,EOS at their target positions:

$$L=-\frac13\left(\ln p(1\mid P)+\ln p(3\mid P,1)+\ln p(EOS\mid P,1,3)\right).$$

For a single position before averaging:

$$\frac{\partial L}{\partial z_k}=p_k-\mathbf1[k=\text{correct token}].$$

If the model assigns probability0.4 to the correct token1, its logit gradient is
-0.6; increasing that logit would reduce this position's loss. Another token
with probability0.2 has gradient+0.2. Averaging and later chain-rule factors
scale these gradients in the actual batch.

The gradient propagates through the output head, final LayerNorm, all residual
branches, FFNs, attention mixing/softmax and QKV projections, then embeddings.
Through attention, an output error can influence several earlier token states.
Residual branches add gradient contributions; they do not make gradients bypass
all trainable sublayers. LayerNorm is differentiable too.

Attention weights A are intermediate activations, not optimizer parameters.
Their derivatives help compute gradients of the persistent QKV parameters.
Embedding table rows used in the forward pass receive gradient contributions;
there are no separate hand-written rules saying how digit5 must relate to digit8.

### 10.1 Backpropagation versus the optimizer step

The mathematical foundation is the same chain rule as in an ordinary FFN.
Backpropagation computes derivatives through the graph in reverse order;
it does not update a layer's weights and then pass through that updated layer.
All derivatives in one backward pass correspond to the parameters used in the
forward pass. After backward has accumulated the parameter gradients, the
optimizer updates the parameters together.

For a local computation y=f(x,theta), an incoming gradient answers: "How would
changing y affect the final loss?" Backward combines it with derivatives of f
to obtain gradients for both x and the parameters theta. The gradient with
respect to x is passed farther backward; the parameter gradient is accumulated
for the optimizer. Intermediate states are normally recomputed on the next
forward pass, not optimized as persistent parameters.

A scalar example shows why all intermediate transformations matter:

$$h=w_1x,\quad o=w_2h,\quad L=\tfrac12(o-t)^2.$$

With x=2, w_1=3, w_2=4 and target t=20, forward gives h=6, o=24 and L=8.
Backward gives:

$$g_o=o-t=4,\quad g_{w_2}=g_oh=24,$$
$$g_h=g_ow_2=16,\quad g_{w_1}=g_hx=32.$$

SGD with learning rate 0.001 would update w_1 to 2.968 and w_2 to 3.976.
The gradient for w_1 used the original w_2=4, not its updated value. A Transformer
uses the same principle with vectors, matrices and branching operations. Our
actual AdamW optimizer uses these gradients with its running moments and weight
decay, rather than applying plain SGD's update directly.

### 10.2 Start at token loss and the output head

For the next-token prediction after the final prompt SEP, the target is digit 1.
Cross-entropy supplies a gradient for every vocabulary logit: p minus the one-hot
target, with the appropriate reduction factor. Thus competing symbols receive
signals too, not just the correct digit.

Write one position's output head using column vectors:

$$\ell=Wh+b,\qquad g_\ell=\nabla_\ell L.$$

Then:

$$g_W=g_\ell h^T,\qquad g_b=g_\ell,\qquad g_h=W^Tg_\ell.$$

The first two gradients train the head. The third sends error information into
the final normalized hidden state. Shared head weights receive summed
contributions from all supervised positions and examples (including any loss
averaging). No argmax is differentiated in this training path: cross-entropy
operates on logits, while argmax is used for generation or metrics.

Ignored -100 labels produce no direct cross-entropy contribution at those
positions. They do not disconnect the corresponding token states from the
computation. A prompt token can still affect a supervised answer prediction
through attention and therefore receive an indirect gradient.

### 10.3 Through final LayerNorm and each block in reverse order

The gradient next passes through final LayerNorm, then the last Transformer
block, then the preceding block, and so on. Inside each block it visits the
second residual/FFN branch before the first residual/attention branch because
this reverses forward execution. Within one block write:

$$N_1=\mathrm{LN}_1(X),\quad U=X+D_1(\mathrm{Attn}(N_1)),$$
$$N_2=\mathrm{LN}_2(U),\quad Y=U+D_2(f(N_2)).$$

Here D_1 and D_2 are dropout operations, not feature dimensions.
At Y=U+F(U), the incoming gradient g_Y reaches U through two paths:

$$g_U=g_Y+J_F(U)^Tg_Y.$$

The identity path contributes g_Y directly. The branch contributes another
term after backward through dropout, FFN and LayerNorm2. These contributions
are added, not selected as alternative routes. The same pattern occurs at the
first residual addition after backward through attention and LayerNorm1.

### 10.4 Through the position-wise FFN and dropout

For one position, let n be its normalized input and write:

$$a=W_1n+b_1,\quad h=\mathrm{GELU}(a),\quad r=W_2h+b_2.$$

Given gradient g_r from the residual branch:

$$g_{W_2}=g_rh^T,\quad g_{b_2}=g_r,\quad g_h=W_2^Tg_r,$$
$$g_a=g_h\odot\mathrm{GELU}'(a),$$
$$g_{W_1}=g_an^T,\quad g_{b_1}=g_a,\quad g_n=W_1^Tg_a.$$

The activation derivative scales each hidden coordinate's gradient. The FFN
itself does not send this gradient to other token positions: that communication
occurs through attention. Its shared weights accumulate contributions across
positions and examples.

For training dropout with keep probability k, forward multiplies each coordinate
by a sampled mask m/k, where m is zero or one. Backward multiplies by the same
saved mask and scale. A dropped branch coordinate has zero gradient through
that dropout operation on this pass; the residual identity path is still present.

### 10.5 Through LayerNorm: coordinates are coupled

LayerNorm computes its mean and variance from all D coordinates at a position.
Backward differentiates through those statistics as well as the final affine
scale and offset. It does not treat the mean and variance as fixed constants.

For one position, define normalized coordinates and output:

$$\hat x=(x-\mu)/\sqrt{\sigma^2+\varepsilon},\qquad y=\gamma\odot\hat x+\beta.$$

Given g_y, let a=g_y multiplied coordinate-wise by gamma. Then:

$$g_x=\frac{a-\mathrm{mean}(a)-\hat x\,\mathrm{mean}(a\odot\hat x)}
{\sqrt{\sigma^2+\varepsilon}}.$$

Means here are over that position's D features. The learned parameter gradients
are g_gamma = g_y multiplied coordinate-wise by x_hat, and g_beta = g_y,
summed over positions and examples. This coupling is within one position,
not across the batch or sequence. Autograd computes these derivatives for us;
we do not implement this formula manually in the lab.

### 10.6 Through head merging and attention's output projection

The learned output projection is another affine layer, so its backward follows
the same rules as the output head. Backward through concatenation simply splits
the incoming feature gradient back into the slices belonging to each head.
It does not average head gradients. Each head then backpropagates through its
own weighted sum and attention weights.

### 10.7 Through attention: gradients reach several positions

For one head, use matrices with positions as rows:

$$Z=AV,\quad A=\mathrm{softmax}(S),\quad
S=QK^T/\sqrt{d_k}+M.$$

Here S includes the fixed causal mask. Given G_Z, the gradients of the weighted
value mixture are:

$$G_V=A^TG_Z,\qquad G_A=G_ZV^T.$$

The first expression routes gradients back to source value vectors. For a
single receiving position i, source j receives A_ij times that receiver's
output gradient through this value path. Contributions from multiple receiving
positions are summed. The second expression measures how changing a selection
weight would change the loss, given the content of the corresponding value.

For a tiny example, suppose one receiving position has weights [0.2,0.3,0.5]
and its two-coordinate output gradient is [2,-1]. Through the value path alone,
the three source value gradients are:

```text
source 1: 0.2 * [2, -1] = [0.4, -0.2]
source 2: 0.3 * [2, -1] = [0.6, -0.3]
source 3: 0.5 * [2, -1] = [1.0, -0.5]
```

This is one receiver's contribution, not the complete source-state gradient.
Query/key paths and other receivers can contribute too.

Softmax couples the scores within each receiving row. For one row with weights
a and incoming weight gradient g_a:

$$g_{s_j}=a_j\left(g_{a_j}-\sum_m a_mg_{a_m}\right).$$

Changing one score changes the whole normalized distribution. A causally masked
source has zero weight and zero score gradient; backward does not open a path
to forbidden future tokens. The fixed mask is not trained.

Finally, backward through the score dot products gives:

$$G_Q=G_SK/\sqrt{d_k},\qquad G_K=G_S^TQ/\sqrt{d_k}.$$

Thus loss affects both the information carried by values and the query/key
features that determine its selection. A source can have a small value-path
gradient but other contributions through its query/key roles; attention weight
alone is not a complete measure of that token's influence on the loss.

### 10.8 Through QKV projections and back into token states

Return to column vectors at one position, with normalized state n:

$$q=W_Qn+b_Q,\quad k=W_Kn+b_K,\quad v=W_Vn+b_V.$$

Each projection receives parameter gradients like any affine layer, for example:

$$g_{W_Q}=g_qn^T,\qquad g_{b_Q}=g_q.$$

Because the same n feeds three projections, their input gradients add:

$$g_n=W_Q^Tg_q+W_K^Tg_k+W_V^Tg_v.$$

In the packed Linear(D,3D) implementation, autograd performs the equivalent
calculation in one operation. Head slices are reassembled before this step.
The gradient then passes through LayerNorm1 and joins the first residual's
identity contribution at X. This resulting gradient enters the preceding block.

A and the Q/K/V tensors are intermediate activations. Their derivatives are
necessary steps in calculating parameter gradients, but optimizer.step does
not directly adjust these tensors. On the next forward pass, the updated
projection parameters produce new activations and new attention weights.

### 10.9 At embeddings: repeated token occurrences accumulate

At the start of the model, position i has:

$$X_i=E[\mathrm{id}_i]+P[i].$$

Backward through this addition contributes the incoming gradient both to the
selected token-embedding row and to the position-embedding row. If digit 5 or
SEP occurs several times, contributions to its shared embedding row are added
across occurrences and examples. In our separate embedding/output-head setup,
unused token rows receive no lookup-path gradient from that pass. Optimizer
weight decay, if enabled, is a separate possible source of parameter changes.

Token IDs themselves are discrete lookup indices; we do not differentiate
with respect to the integer ID or change digit 5 into digit 8 by gradient descent.
We change the continuous vectors stored in the embedding table. There is no
hand-written derivative rule describing the mathematical relationship between
the symbols 5 and 8.

Teacher-forced answer tokens are also discrete supplied inputs. Later losses
can train their embedding rows, but do not backpropagate through the act of
choosing an earlier token: generation/argmax is not part of this training graph.

### 10.10 What is special about Transformer backward?

The chain rule is unchanged. The distinctive graph structure determines where
gradients travel and add:

| Component | Backward behavior |
|---|---|
| Affine layers and FFNs | Standard matrix derivatives and activation derivatives |
| Residual additions | Add identity-path and learned-branch contributions |
| LayerNorm | Couple feature-coordinate gradients through mean and variance |
| Attention value mixing | Route gradients between allowed token positions |
| Attention softmax and Q/K scores | Train the input-dependent selection of information |
| Shared projections and embeddings | Accumulate contributions from all uses |
| Causal mask | Block the same forbidden position relationships as in forward |

After all these contributions are accumulated, optional gradient clipping and
optimizer.step operate on the parameter gradients. The model is still trained
against the answer tokens; none of these derivatives explicitly instructs a
particular layer to perform addition, carry a digit or implement a named rule.

## 11. Same optimization framework in both cases

```mermaid
flowchart TD
    W["Current trainable parameters"] --> F["Forward prediction"]
    F --> L["Loss against reference"]
    L --> G["backward: chain-rule gradients"]
    G --> U["optimizer.step: parameter updates"]
    U --> W
```

```python
optimizer.zero_grad(set_to_none=True)
prediction = model(inputs)
loss = objective(prediction, labels)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
```

This is schematic: our Transformer returns logits and attention maps, and its
CE ignores-100 labels. In the arithmetic/modular labs AdamW maintains running
first/second gradient moments to adapt parameter steps. The earlier numeric
SGD update illustrates the gradient direction, not AdamW's exact update.
Weight decay, if enabled, is an additional shrinkage term; the comparison lab
sets it to0 while modular training uses0.01.

`eval()` disables dropout, not autograd. `no_grad()` disables graph recording.
Inference normally uses both. The optimizer never sees mathematical rules; it
sees gradients of the supplied objective.

## 12. Modular math: explicit duties for two independent networks

Use the already observed example:

$$f(x)=42x^4,\qquad f'(x)=(42\cdot4)x^3=168x^3.$$

In modular_math, duties are assigned through **different datasets and a mandatory
message interface**, not by naming internal Transformer layers.

```mermaid
flowchart TD
    S["Source42*x**4"] --> P["Deterministic parse and serialization"]
    P --> M1["Structure Transformer"]
    M1 --> C["Decoded coefficient, multiplier, power, zero"]
    C --> Z{"Predicted zero?"}
    Z -->|"yes"| O0["Output0; skip arithmetic"]
    Z -->|"no"| P2["Serialize predicted coefficient and multiplier"]
    P2 --> M2["Arithmetic Transformer"]
    M2 --> A["Decode predicted product"]
    A --> O["Format product with predicted power"]
    C --> O
```

The initial parser validates the restricted monomial syntax and extracts a,n
for canonical serialization. This is not a learned general mathematical-language
parser. It does not differentiate the expression in the inference path.

### 12.1 Structure network's input

For42*x**4:

```text
BOS DIFF MUL NUM 4 2 END POW X NUM 4 END SEP
```

This is prefix notation for the source monomial,13 tokens. The structure network
runs its own embedding tables and full Transformer block stack, then generates:

```text
COEFF NUM 4 2 END
DEGREE NUM 4 END
POWER NUM 3 END
ZERO 0 EOS
```

Decode into:

```json
{
  "coefficient": 42,
  "multiplier": 4,
  "power": 3,
  "zero": false
}
```

`DEGREE` encodes the multiplier in the contract: original exponent4. `POWER`
encodes the output exponent3. The field is not the product168.
The network is trained to copy/select coefficient42, supply multiplier4,
predict power3 and identify nonzero derivative. No internal block is guaranteed
to perform exactly one of those duties.

### 12.2 What crosses the boundary

Only the **decoded predicted fields** cross the interface. The controller builds:

```text
BOS MUL NUM 4 2 END SEP NUM 4 END SEP
```

The arithmetic network receives the two predicted operands42 and4, as a new
11-token prompt. It does not receive the first network's hidden states,
attention maps, gradients or the original expression as fallback input.
It also has its own learned embeddings, even though both models share token names.

The power3 stays with the controller for final formatting. It is not needed to
compute42 times4, so it is not in the arithmetic prompt.

### 12.3 Arithmetic network and final assembly

The second network runs its own blocks, then generates:

```text
NUM 1 6 8 END EOS
```

The decoder obtains168. Code combines **predicted168** with **predicted power3**
to display168*x**3. Formatting is deterministic; multiplication is not secretly
recomputed to repair the learned coefficient. If a network predicts a wrong
number, the pipeline preserves it unless the response fails format validation.
A zero coefficient can be canonically formatted as0.

If the first network predicts `zero=true`, the controller emits0 without calling
arithmetic. This flag is itself a learned responsibility and can be wrong.

## 13. Where gradients go in modular training

The networks are trained in **separate runs**:

| Training run | Inputs/labels | Updated parameters | Unaffected parameters |
|---|---|---|---|
| structure | Source monomial → reference message | Structure embeddings, blocks and head | Entire arithmetic model |
| arithmetic | Operand pair → reference product | Arithmetic embeddings, blocks and head | Entire structure model |

For this example:

- Structure CE compares its predicted message tokens with coefficient42,
  multiplier4, power3 and zero0.
- Arithmetic CE compares its predicted product tokens with NUM1 6 8 END EOS.

Each loss uses teacher forcing and backpropagates through its own Transformer.
The other network is neither loaded nor updated by that training command.

```mermaid
flowchart TD
    DS["Structure examples and message labels"] --> NS["Structure network"]
    NS --> LS["Structure cross-entropy"]
    LS --> GS["Gradients and optimizer S"]
    GS --> NS
    DA["Arithmetic examples and product labels"] --> NA["Arithmetic network"]
    NA --> LA["Arithmetic cross-entropy"]
    LA --> GA["Gradients and optimizer A"]
    GA --> NA
```

The diagram shows two disconnected optimization graphs. At pipeline inference,
they are connected by decoded discrete messages, but no training/backward pass
runs there. Argmax/decoding does not provide ordinary differentiable end-to-end
routing. Our separate modular training does not attempt to backpropagate final
pipeline error across that boundary.

This differs from the later straight-through bottleneck experiment, which uses
a surrogate gradient across a discrete forward interface. It also differs from
intermediate_math, where a diagnostic head did not force downstream computation
to use its message. Here the message is obligatory input to network2.

## 14. Distinguish upstream and downstream failures

| Structure prediction | Arithmetic result on received input | Consequence |
|---|---|---|
|42,4,power3|168|Correct168*x**3|
|42,4,power3|158|Arithmetic error:158*x**3|
|42,3,power3|126|Arithmetic correct on its input; structure multiplier wrong|
|42,4,power4|168|Coefficient correct; structure output power wrong|
|zero=true|Skipped|Wrong0 for this source|

The third case is why module accuracy on its actual received input differs from
whole-pipeline accuracy. The second module cannot infer the lost original4 from
a prompt containing42 and3 alone.

For constants, a wrongly copied coefficient can be mathematically irrelevant if
the zero flag correctly bypasses arithmetic. Therefore exact message accuracy
and final derivative accuracy are separate metrics.

In our reports:

| Field | Interpretation |
|---|---|
| structure_contract_correct | All predicted message fields match their reference |
| structure_with_exact_arithmetic_correct | Would this predicted message yield the correct derivative with a perfect multiplier? |
| arithmetic_on_received_input_correct | Was the generated product correct for the operands actually passed? |
| correct | Is the final pipeline derivative correct? |

The exact-arithmetic field is a **diagnostic counterfactual**, not a replacement
for the generated product. References are introduced after inference in score().

## 15. Reading the real code

| Location | Responsibility |
|---|---|
| modular_math/contracts.py | Vocabulary, serialization, message grammar and parsers |
| [transformer_core.py](../transformer_core.py) | Shared embeddings, attention, FFN and normalization used by each module |
| modular_math/train_module.py | Train one selected role using its own dataset and optimizer |
| modular_math/pipeline.py: forward | Pass only predicted message values; zero branch; assemble output |
| modular_math/pipeline.py: score | Add references and diagnose errors after inference |

Existing inference command, if these checkpoints are present:

```bash
cd ~/python_workspace/transformer-demo/modular_math
python3 run_pipeline.py \
  --structure runs/structure --arithmetic runs/arithmetic-depth8 \
  --expr '42*x**4'
```

This guide does not change code/checkpoints or launch retraining. The structure
and arithmetic depths can differ (for example4 and8 blocks). Depth is configured
per network; division of duties comes from their tasks and interface, not depth.

## 16. Three different kinds of intermediate representation

| Design | Intermediate object | Is downstream forced to use it? | Training route |
|---|---|---|---|
| Ordinary hidden layers | Learned vectors without prescribed meanings | Later layers use their vectors | End-to-end differentiable |
| Generated scratchpad | Observable products/sums as tokens | Later generated tokens can attend to them; correctness not enforced | Teacher-forced next-token training |
| modular_math | Typed predicted message between networks | Yes; no hidden-state bypass | Separate supervised module training |

A scratchpad makes steps observable but does not prove the model internally
executes them faithfully. A module boundary enforces what information is
available downstream but does not guarantee that the information is correct.
Both are useful tools for learning and diagnosis, with different guarantees.
