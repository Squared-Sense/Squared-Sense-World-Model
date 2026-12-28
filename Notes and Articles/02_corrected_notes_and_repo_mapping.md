# Corrected Research Notes & Repository Cross-Reference

> This document cleans up grammar, phrasing, and minor technical typos from the handwritten notes (`01_raw_ocr_transcript.md`) while **preserving your exact voice, framing, and narrative intent**. Beneath each section, a **Repo Alignment Check** notes how the current codebase matches—or slightly differs from—the draft notes.

---

## 1. Writing Style & Framing Extracted from Your Notes

Your notes already define how the **Theory & Research Article** should be written:
- **Concept-first, intuition-first:** Explain *why* a mechanism exists before giving shapes or formulas (e.g., *"it budgets attention between channels"*, *"wasting compute guessing irrelevant voxels"*).
- **Honest scientific narrative:** Do not hide negative or surprising findings. The story explicitly includes *why* M1 (with LSTM memory) degraded compared to M2 (static Spatial JEPA), how data leakage into the State LSTM showed up during the shuffled-actions test, and how the inverse dynamics model clarified that hypothesis.
- **No fluff, visual-friendly structure:** Every concept maps cleanly to a diagram, a mental model, or an ablation—which is ideal for both a long-form research article and a scene-by-scene video script.
- **Editorial decisions already made in your notes:**
  - `Hazard AUROC` is marked **`<Removed>`**.
  - `V2 idea: Spatial DNC` is flagged as a future direction/aside.
  - Note on `Stage 1B` / `EMA`: EMA belongs conceptually to **Stage 1A** (and Phase 2 spatial anchoring in Stage 1B) rather than solely to Stage 1B.

---

## 2. Corrected Theory Notes (by Topic)

### 2.1 Spatial Backbone: ConvNeXt 3D, SE Gate & CoordConv 3D

#### Depthwise Convolution & ConvNeXt 3D
In a standard 3D convolution, every filter mixes all input channels together. In a **depthwise 3D convolution (`d-conv`)**, each input channel is convolved with its own separate `3 × 3 × 3` spatial filter—meaning **no channel mixing** during the spatial filtering step.

For Squared Sense, every concentric voxel shell has shape `[16 × 16 × 16]` with `16` channels. Inside each `ConvNeXt3DSEBlock`, the data flows through:
1. **Depthwise 3D Convolution** (`3 × 3 × 3`, one filter per channel)
2. **LayerNorm** (normalizes to $\mu = 0, \sigma = 1$)
3. **Linear Expansion** (pointwise channel expansion)
4. **GELU** activation
5. **Linear Reduction** (compresses channels back down)
6. **SE Gate** (Squeeze-and-Excitation channel attention)
7. **Residual skip connection** (`x + h`)

> **Repo Alignment Check (`models/cnn3d.py`):**
> - Exact match on `dwconv` (`3×3×3`, `feature_group_count=dim`) → `LayerNorm` → `Linear(dim, dim*4)` → `GELU` → `Linear(dim*4, dim)` → SE gate → `x + h`.
> - **Correction 1:** Your small top-right sketch mentioned `layer scale`, which is *not* present in `models/cnn3d.py` (the block uses the SE gate directly on the residual branch).
> - **Correction 2:** Your SE gate diagram wrote `ReLU`, whereas the implemented code in `models/cnn3d.py` (line 101) uses **`GELU`**.

#### Squeeze-and-Excitation (SE) Gate
The SE gate summarizes the entire 3D feature volume into a global channel summary using **global average pooling (`mean`)**, reduces it through a bottleneck, activates it, expands it back, and passes it through a **sigmoid ($\sigma$)** to produce a multiplicative score between 0 and 1 for each channel. Intuitively, **it budgets attention between channels**, letting the network amplify or suppress features depending on the input scene.

#### CoordConv 3D
Inspired by Uber AI, **CoordConv 3D** appends each voxel's normalized `(x, y, z)` coordinates (in `[-1, +1]`) as 3 extra constant feature channels. Because standard convolutions are translation-equivariant, adding coordinates lets convolutions and MLPs make **location-aware decisions**.
- Input shape: `(N, 16, 16, 16, 16)`
- Output shape: `(N, 16, 16, 16, 19)` (the 3 coordinate channels are non-trainable constants attached during the forward pass).

> **Repo Alignment Check (`models/cnn3d.py`):** Exact match (`CoordConv3D` stores a plain JAX array `self.grid`, not an `nnx.Param`, and concatenates along the channel axis).

#### Siamese Voxel CNN & Tokenization
All 3 concentric LOD shells (`3 × 16 × 16 × 16 × 16`) are folded into the batch dimension so the **exact same weights** (a Siamese network) process every scale:
1. **CoordConv 3D:** `(N, 16³, 16) → (N, 16³, 19)`
2. **Stem (3D Conv, `2³`, stride 2 + LayerNorm):** `(N, 16³, 19) → (N, 8³, 64)` — performs volumetric compression while lifting the 19 raw channels to 64 learned local geometric features.
3. **Stage 1:** `2 × ConvNeXt3DSEBlock(64)`
4. **3D Downsample Conv (`2³`, stride 2 + LayerNorm):** `(N, 8³, 64) → (N, 4³, 128)`
5. **Stage 2:** `2 × ConvNeXt3DSEBlock(128)`
6. **3D Projection (`1³` Conv):** `(N, 4³, 128) → (N, 4³, 256)`
7. **Batch Reshape:** Flattens each shell to `4³ = 64` tokens of dim `256`, yielding `3 × 64 = 192` tokens per observation.

> **Repo Alignment Check (`models/cnn3d.py`):** Exact match on every shape and layer. Total CNN parameters: **470,944**. (Note: your text wrote *"1³ conv / MLP expansion"*; in code it is a `1×1×1` `nnx.Conv` projecting `128 → 256`.)

---

### 2.2 Stage 1A: Spatial JEPA & VICReg

#### Why JEPA instead of Generative Models?
Generative architectures try to reconstruct every pixel or voxel in exact detail, wasting compute predicting specific details that may be irrelevant to navigation or understanding. **JEPA (Joint-Embedding Predictive Architecture)** instead predicts *meaning* in a **latent embedding space**.

#### Teacher–Student Setup
1. **Context Encoder (Student):** Sees *only* the visible regions of the input (masked tokens are literally dropped).
2. **Target Encoder (Teacher):** Sees the *entire* unmasked scene and produces ground-truth target embeddings.
3. **Predictor:** A lightweight Transformer/linear predictor takes the student's **96 visible outputs**, inserts **96 `[MASK]` tokens** at the hidden positions, and predicts the embeddings of those 96 hidden locations.

The loss grades **only the 96 hidden guesses**, comparing the predictor's outputs against the teacher's corresponding 96 target embeddings.

> **Repo Alignment Check (`models/transformer.py`):** Exact match—each `16×16×16` shell becomes `4³ = 64` tokens (`192` total across 3 LODs). Note that the `JEPAPredictor` is specifically a **2-layer Pre-LN Transformer** with input/output projections (1,001,920 params), not just a single linear layer.

#### Block Masking & Cross-LOD Correspondence
Each shell is split into **8 disjoint `2 × 2 × 2` blocks**. We mask **4 blocks (32 tokens) per shell** and leave the rest visible (`96` visible, `96` masked).
- Masking whole `2³` regions reduces trivial "cheating" via local interpolation from adjacent tokens (though ConvNeXt's receptive field still leaks a small hint—much less than single-token masking).
- At the same time, **cross-LOD correspondence** acts as an intended shortcut: predicting hidden detail in one scale can draw on complementary context from the other scales.

#### Representation Collapse & VICReg
If the loss only tried to make the student match the teacher, both could trivially collapse to outputting the **same constant vector**, driving prediction loss to zero while destroying all information.

**VICReg (Variance–Invariance–Covariance Regularization)** prevents collapse with three components:
1. **Invariance (`Smooth L1 loss`):** Match the predictor's hidden embeddings to the teacher's hidden embeddings.
2. **Variance:** If any feature dimension's standard deviation drops below 1, penalize it.
3. **Covariance:** Compute the covariance matrix across dimensions and penalize off-diagonal correlations so dimensions encode distinct information.

$$\mathcal{L}_{\text{Spatial}} = \text{SmoothL1}(\text{pred}, \text{teacher}) + \alpha \cdot \mathcal{L}_{\text{var}}(\text{context}) + \beta \cdot \mathcal{L}_{\text{cov}}(\text{context})$$

> **Repo Alignment Check (`train/losses.py`):** Exact match. Defaults: $\alpha = 0.1$, $\beta = 0.04$, `gamma = 1.0`, `beta_huber = 1.0`.

#### Exponential Moving Average (EMA)
EMA is a weighted running average that emphasizes recent values and gradually forgets older ones without storing history:

$$\theta_{\text{ema}}^{(t)} = m \cdot \theta_{\text{ema}}^{(t-1)} + (1 - m) \cdot \theta^{(t)}$$

Both student and teacher start with identical weights; the only difference is what they see. At each step with $m = 0.996$, the teacher keeps `99.6%` of its previous weights and mixes in `0.4%` of the student's latest weights.

> **Repo Alignment Check (`docs/TRAIN_CONTRACT.md` & `train/losses.py`):** Good refinement to mention in the article: in the actual codebase, $m$ starts at `0.996` and follows a **cosine schedule from `0.996 → 1.0`** over total training steps.

---

### 2.3 Stage 1B: Temporal JEPA & Dual-LSTM Architecture

The goal of Stage 1B is to teach the agent **temporal physics, shifts, motion, and changes in direction**.
*(Side note preserved from your draft: **V2 Idea — Spatial DNC**.)*

The **5 core components** of the temporal architecture (`models/temporal_lstm.py`):
1. **`192 → 24` Memory Slot Compression:** Running a separate memory unit on all 192 tokens would be slow. A `2 × 2 × 2` spatial mean pooling per shell produces **24 coarse memory slots** (8 per LOD shell).
2. **Ego-Motion Shifting:** The 3D memory grid is centered on the agent. Before updating memory at each step, we physically shift the previous memory grid backward by the agent's displacement. Because movement is typically a fraction of a slot, **trilinear interpolation** is used—a weighted average across neighboring memory blocks based on how far the agent moved.
3. **Two Memories (Dual-LSTM):**
   - **Spatial LSTM:** Remembers *what is where* across the 24 coarse 3D slots over time.
   - **State LSTM:** Remembers *what the agent's body is doing* (proprioceptive state).
4. **Context Cross-Attention:** The State LSTM projects the agent's body state into a **Query** token that scans the 24 spatial memory slots (**Keys/Values**) to pull out what matters for the downstream context.
5. **JEPA Future Prediction:** The fused context is combined with the action taken and passed through a small MLP to predict the next moment's pooled world embedding.

> **Repo Alignment Check (`models/temporal_lstm.py`):** Exact match on all 5 components (`ego_motion_shift_3d` with `order=1` trilinear `map_coordinates`, `spatial_lstm` hidden dim `192`, `state_lstm` input `12` / hidden `64`, `QueryCrossAttentionBlock`, action-conditioned MLP predictor, plus auxiliary IDM head). Total params: **807,564**.

---

### 2.4 Metrics, Controls & Diagnostic Findings

- **Training Losses:** *(Placeholder heading in notebook Page 9—will pull exact curves/stats from `checkpoints/*/metrics.jsonl` when writing the article.)*
- **Representation Health — RankMe:** Measures how many of the `256` embedding dimensions are actively used, computed via the entropy of the singular values of the embedding matrix (scale `1 → 256`).
- **$R^2$ Score (Linear Probe):** Tests whether a simple linear model can read continuous physical/spatial quantities directly from the frozen embeddings.
- ~~**Hazard AUROC**~~ — **Removed** (per your note).
- **Temporal Check (Multi-Step Rollout):**
  - **L1 Error:** Captures both direction *and* magnitude of prediction error.
  - **Cosine Similarity:** Captures direction only.
  - **Static Persistence baseline:** Assumes nothing changed; tests whether M1 actually models motion.
- **Ablation & Sanity Controls:**
  - **Ego-Shift Ablation:** Turns off the 3D memory shift. Observed little movement in performance—likely because the model was trained *with* ego-shift active and relied little on it under these benchmarks.
  - **Shuffled Actions Control:** Scrambles the action vector to test causal action conditioning. Because of **data leakage into the State LSTM**, the model could still partially infer its motion/actions without relying purely on the action vector.
  - **Inverse Dynamics Model (IDM):** Given *before* and *after* embeddings, tries to classify which of the **12 actions** occurred in between. Achieving only **`~20%` accuracy** (note: random chance across 12 actions is `8.33%`) softened the strong leakage hypothesis: the model cannot reliably reconstruct the exact action from state alone, though it can recover *some* signal about what it was doing.

> **Repo Alignment Check (`eval/eval_temporal_dynamics.py` & `eval/run_revision_diagnostics.py`):** Exact match on the 3 controls (Persistence, Shuffled Actions, Ego-Shift OFF) and IDM evaluation (`vs. 8.33% random chance`). Exact numerical results can be pulled from `results/` JSON files when we write the full article.

---

### 2.5 Why M1 (LSTM) Underperformed M2 (Static Spatial JEPA)

**Core Theoretical Insight — Markovianness of the Evaluation Tasks:**
- A task or evaluation is **Markovian** when the current observation alone contains everything needed to predict or act well—meaning past memory, ego-motion shifting, and long-horizon history provide **no extra signal**.
- A task is **non-Markovian** when key information is hidden from the current frame and must be inferred over longer horizons.

**Observed Finding:**
- All **4 evaluation tests** turned out to be **strongly Markovian**.
- **M2 (static Spatial JEPA) outperformed M1 (Dual-LSTM) almost everywhere**—showing little to no advantage from LSTM memory, and in fact **degrading** performance.
