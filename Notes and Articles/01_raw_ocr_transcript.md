# Raw OCR Transcript — Handwritten Research Notes (Squared Sense)

> Faithful page-by-page transcription of the 12 uploaded notebook images (in upload order). Unclear words are marked `[?]`, crossed-out text is noted where relevant, and reverse-side bleed-through is ignored.

---

## Page 1 — `media_1798290387261_29f6a3c0.jpg`
**Header:** `Squared Sense`

### ConvNeXt
- `d-conv -> depthwise convolution`
- `Each input channel is convolved with its own separate spatial filter (No channel mixing)`

**Top-right diagram:**
```
Input ──┬─> [d-conv]
        │      │ Layer Norm
        │      ▼
        │   [conv] ──> layer scale [?]
        │      │ GELU
        │      ▼
        │   [conv] ──> layers / reduction [?]
        │      │
        └───> (+) ──> Output
```

**Section: `For SqSense`**
- Diagram of 3D cube with `3 x 3 x 3 x 1 filter`
- `Unique about all channels`
- `For all LODs  [16 x 16 x 16] x [16] -> channels`

**Main vertical flow diagram:**
```
(3D voxel cube)
    │
    ▼
Layer Norm
Normalizes to μ = 0, σ = 1
    │
    ▼
Linear Expansion
    │
    ▼
  GELU
    │
    ▼
Linear Reduction
    │
    ▼
 SE Gate
    │
    ▼
```

### SE Gate
- `-> involves a mean to compress all the information and combine it [global summary]`
- `-> generate multiplicative gating dependent on input by giving the outputs of the convolutions a score`

**Bottom SE Gate diagram:**
```
mean -> [ ] -> [ ] -> ReLU -> [expand] -> σ -> (*) -> output
              reduce                            ▲
                                                │
                      "It budgets attention between channels"
```

---

## Page 2 — `media_1798290393310_12ccd715.jpg`

### CoordConv 3D
- `-> Inspired by Uber AI,`
- `By appending each voxel's normalized coordinates as extra feature channels, convolutions & MLPs can make location-aware decisions`

**Initializes as:**
- Three 3D cubes labeled: `[ x ]`  `[ y ]`  `[ z ]`
- `Three channels normalized to [-1, +1]`
- `Forward pass just attaches these extra channels onto incoming input`
- `N x 16 x 16 x 16 x 16 -> N x 16 x 16 x 16 x 19`

### Siamese Voxel CNN
**Flow diagram:**
```
[ ] [ ] [ ]
3 x 16 x 16 x 16 x 16
    │
    ▼
"LODs combine into batch for Siamese networks"
    │
    ▼
[CoordConv]
    │
    ▼
[3D Convolution Layer]
    │
    ▼
[2 x ConvNeXt]
    │
    ▼
[3D Conv Downsample]
    │
    ▼
[2 x ConvNeXt Block]
    │
    ▼
[3D Conv Projection]
    │
    ▼
[Batch Reshape]
    │
    ▼
[Tokens]
```

---

## Page 3 — `media_1798290399549_8cffbe76.jpg`

### 3D Convolution Layer `<the stem>`
- `2^3 stride-2  3D convolution layer`
- `followed by a Layer Norm: (N, 16^3, 19) -> (N, 8^3, 64)`
- `-> Performs volumetric compression while lifting the 19 raw channels to 64 learned local geometric features`
- `=> All ConvNeXt blocks are followed-up by SE gates mimicking feature-specific attention`

### 3D Downsample Conv
- `A second 2^3 layer:  N, 8^3, 64 -> N, 4^3, 128`

### 3D Projection
- `1^3 conv / MLP expansion`

---

## Page 4 — `media_1798290404671_98a6420a.jpg`

### Spatial JEPA
- `-> The core idea of JEPA is trying to predict meaning given data in the form of tokens in a latent space`
- `-> Generative Architectures`
  - `-> given a scene the model will try to generate every "pixel" / "voxel" in perfect detail which wastes a lot of compute guessing specific details which may or may not be irrelevant.`
- `JEPA tries to generalize by trying to get meaning out of it and use that for internal application.`

**`To do it :-`** *(crossed-out heading: `Context Encoder`)*
- `JEPA uses a teacher student training method to make embedding vectors.`
- `In our application it looks like this. A certain area of the input is hidden / masked out. Actually literally just dropped.`

1. **`[Context Encoder]`** :- `the [Student] looks only at the visible regions of the input and tries to guess some vector in its output.`
2. **`[Target Encoder]`** :- `the [Teacher] looks at the whole picture and turns them into the ground truth.`
3. **`[Predictor]`** :- `A really small linear/Transformer [? written: "A really small linear. It takes"] the student 96 visible outputs, put 96 [Mask] tokens in the hidden spots and predicts the embedding of those 96 hidden parts.`

---

## Page 5 — `media_1798290409988_6ec4389a.jpg`

- `The loss grades only the 96 hidden guesses.`
- `We compare the predictor's hidden embeddings against the teacher's 96 hidden embeddings.`

---

### Stage 1A — Spatial JEPA
`One of two JEPA training pipeline`

**Flow diagram:**
```
Each shell [16 x 16 x 16] x 16
    │
    ▼
CoordConv 3D
    │
    ▼
Siamese 3D ConvNeXt
    │  (4^3 = 64 tokens per shell)
    ▼
Concat
    │
    ▼
[192 tokens]
```

- `Each shell is split into 8 disjoint 2^3 blocks. We mask 4 blocks (32 tokens) per shell, rest visible.`
- `=> Masking whole 2^3 regions prevent a little bit of cheating by interpolating adjacent fields. Still because of the ConvNeXt, it still does get a little very small hint regardless but it much less.`
- `=> Another thing is that we encourage the model to cheat in the intended way just a little bit so it gets a bit of cross LOD correspondence.`

### Representation Collapse
- `To match invariance both the student & teacher move toward a singular value where loss becomes zero [but] all representation [collapses]`

---

## Page 6 — `media_1798290416657_f55dd270.jpg`

### VICReg `<Variance Invariance Covariance Regularization>`
`3 parts of the loss function`

- **INVARIANCE** `[L1 loss]`
  - `-> Basically try to match outputs with the teacher`
- **VARIANCE**
  - `If a channel's std drops below 1, it is penalized`
- **COVARIANCE**
  - `We calculate the covariance matrix between all the dimensions and penalize highly correlated ones`
- `This forms the loss functions that counter representation collapse.`

```
loss = smooth L1 (pred, teacher)
     + α * var_loss (context)
     + β * cov_loss (context)
```

---

## Page 7 — `media_1798290422261_312ce566.jpg`

### Stage 1B — Temporal JEPA
`This is the second part of the training. The goal for this one is to teach the agent temporal physics and shifts and motion, change in direction etc.`

- **`[BTW]`** `V2 idea: Spatial DNC (some sort of)`

### Exponential Moving Average
- `EMA is a weighted running average that gives more weight to recent values and gradually forgets old ones, without storing the past`

$$\theta_{\text{ema}}^{(t)} = m \cdot \theta_{\text{ema}}^{(t-1)} + (1 - m) \cdot \theta^{(t)}$$

- `m (momentum) is a number close to 1`
- `Every step, the teacher keeps 99.6% of its previous weights and mixes in 0.4% of the student's latest weights`
- `So both student and teacher start off with the same weights, the only difference is the inputs`

---

## Page 8 — `media_1798290426182_8c233270.jpg`

### 5 important parts of the architecture

1. **`192 -> 24 memory slot compression`**
   - `Running a separate memory unit on every one of the 192 tokens will be slow.`
   - `-> A 2x2x2 mean pooling is used to form 24 coarse memory slots.`

2. **`Ego Motion Shifting`**
   - `The 3D memory grid is centered on the agent.`
   - `Before updating memory at each step, we physically slide the old memory grid backward by how far the agent moved.`
   - `-> Because movement is usually a fraction of a slot, trilinear interpolation is used. (Basically a sort of weighted avg between memory blocks based on how much it moved.)`

3. **`Two Memories`**
   - `Spatial LSTM :- Remember what is where in the 24 coarse 3D slots over time`
   - `State LSTM :- Remembers what the agent's body is doing`

4. **`Context Cross Attention`**
   - `The state LSTM turns the agent's body state into the Query and scans the spatial memory slots to pull what matters given the downstream context.`

5. **`JEPA Prediction`**
   - `We combine the fused context with the action the agent took, pass it through a small MLP [to] guess the next moment's world embedding.`

---

## Page 9 — `media_1798290429922_087b9341.jpg`

### Metrics
- **`The Training Losses`**
*(Note: The rest of this page is blank; faint reversed ink visible in the photo is bleed-through from Page 10.)*

---

## Page 10 — `media_1798290434112_398ccffc.jpg`

### Representation Health — RankMe
- `-> Measure out of all dimensions how many of them are actually being used.`
- `-> Scale - 1 -> 256 (because spatial encoder used 256-D [embeddings])`
- `Takes singular values of the embedding and measures how evenly spread out they are using entropy`

### R² Score (Linear Probe)
- `Can a dumb linear model read continuous numbers directly from embeddings`

### ~~Hazard AUROC~~ `<Removed>`

### Temporal Check -> Multi step rollout
- `L1 error : Measures both direction and size of prediction`
- `Cosine similarity : Measure direction only`
- `-> Static Persistence`
  - `guesses nothing changed`
  - `M1 does model motion`

---

## Page 11 — `media_1798290437506_43ae2309.jpg`

### Ego Shift
- `-> Turns off 3D memory shift`
- `-> *Pointless* since model is trained on ego-shifted and it still didn't budge much`

### Shuffled Actions
- `-> Scrambles the Action buttons`
- `-> Because of data leakage into state LSTM it contained info to infer its actions without relying on the action vector`

### Inverse Dynamics Model
- `It looks at the before and after embeddings and tries to guess which of the 12 actions happened in between.`
- `This proved the hypothesis otherwise because this only proved to have a ~20% accuracy`
- `So it's not like the model can accurately predict the actions done just by looking at the state, but it can recover some of what it was doing.`

---

## Page 12 — `media_1798290442545_208360b6.jpg`

### Failure of Test Cases
`-> Analysis of why M1 LSTM Model [failed/underperformed]`

#### `-> Markovianness of the tests`
- `A task or evaluation is Markovian when the current observation alone contains everything needed to predict or act well, meaning past memory, motion shifting and long-horizon history provide no extra signal.`
- `A task is non-Markovian when key information is hidden from the current frame and must be inferred over long horizons.`

---

`All our 4 tests turned out to be incredibly Markovian`

- `-> M2 performed better than M1 basically everywhere`
  - `that means there was little to no advantage of the LSTM memory`
  - `-> it actually degraded the model`
