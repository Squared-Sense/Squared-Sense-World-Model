# Squared Sense: A Multi-LOD 3D JEPA World Model — Theory, Architecture, and What Actually Happened

> **Type:** Theory & Research Article (not API/code documentation)  
> **Source:** Synthesized and corrected from handwritten research notes (`01_raw_ocr_transcript.md`, `02_corrected_notes_and_repo_mapping.md`) and verified against the current repository state and evaluation logs.  
> **Note:** Sections marked `[TO BE ADDED: ...]` are intentional placeholders for details, figures, or commentary you want to expand later.

---

## Abstract / Opening Hook

Most world models try to understand a 3D environment by learning to **reconstruct it**—guessing every pixel or every voxel in full detail. In a rich 3D world like Minecraft, that wastes an enormous amount of compute predicting tiny surface details that rarely matter for deciding where to go or avoiding hazards.

**Squared Sense** takes a different approach: instead of reconstructing raw geometry, it uses a **Joint-Embedding Predictive Architecture (JEPA)** to predict *meaning* directly in a latent embedding space. It pairs a **multi-LOD concentric 3D ConvNeXt encoder** with a **Teacher–Student masked prediction objective (Stage 1A)** and an **ego-motion-compensated Dual-LSTM temporal integrator (Stage 1B)**.

This article walks through the theory behind every design choice—from how a voxel shell becomes tokens, to how we stop representations from collapsing, to how we stress-tested the temporal memory—and ends with the most important scientific surprise of the project: **why our static spatial model (M2) beat our recurrent temporal model (M1) almost everywhere.**

> `[TO BE ADDED: Brief personal origin story / motivation for Squared Sense and link to demo video or paper PDF.]`

---

## 1. How the Model Sees: Multi-LOD 3D Spatial Encoding

Rather than feeding the agent a single uniform 3D grid, Squared Sense observes its surroundings through **3 concentric `16 × 16 × 16` voxel shells** centered on the agent:
- **LOD-0 (1× scale):** Fine local detail right around the agent.
- **LOD-1 (2× scale):** Mid-range structure and obstacles.
- **LOD-2 (4× scale):** Coarse distant terrain and layout.

Every voxel holds **16 feature channels** (occupancy, hazards, terrain categories, etc.), giving an input of shape `3 × 16 × 16 × 16 × 16` per step.

### 1.1 CoordConv 3D: Making Convolutions Location-Aware
Standard convolutions are translation-equivariant: a filter applies the same rule everywhere in the volume without inherently knowing *where* it is inside the shell. Inspired by **Uber AI's CoordConv**, we append each voxel's normalized `(x, y, z)` coordinates in `[-1, +1]` as **3 extra constant channels** during the forward pass:

$$(N,\; 16,\; 16,\; 16,\; 16) \longrightarrow (N,\; 16,\; 16,\; 16,\; 19)$$

These coordinate channels are **not** trainable weights—they are simply attached so downstream convolutions and MLPs can make location-aware decisions (for example, distinguishing a solid block directly underfoot from one at the ceiling or far edge of the shell).

### 1.2 Depthwise Convolution & ConvNeXt 3D Blocks
In a standard 3D convolution, every filter mixes all input channels together. In a **depthwise 3D convolution (`d-conv`)**, each input channel is convolved with its own separate `3 × 3 × 3 × 1` spatial filter—meaning **no channel mixing** happens during the spatial pass.

Channel mixing is handled afterward by a pointwise MLP inside each **ConvNeXt 3D SE block** (`models/cnn3d.py`):

```mermaid
flowchart TD
    A["Input Volume (x)"] --> B["Depthwise 3D Conv (3x3x3, per channel)"]
    B --> C["LayerNorm (μ = 0, σ = 1)"]
    C --> D["Linear Expansion (dim → 4 × dim)"]
    D --> E["GELU"]
    E --> F["Linear Reduction (4 × dim → dim)"]
    F --> G["SE Gate (channel attention)"]
    G --> H["Residual Add (+)"]
    A --> H
    H --> I["Output"]
```

*(Correction from draft notes: the residual branch does not use LayerScale; it applies the Squeeze-and-Excitation gate directly before the skip connection.)*

### 1.3 Squeeze-and-Excitation (SE) Gate: Budgeting Attention Between Channels
After the MLP transforms local features, the **SE gate** creates a global summary of the entire 3D volume using **global average pooling (`mean`)**. That vector is compressed through a bottleneck, activated with **`GELU`** *(corrected from `ReLU` in the handwritten sketch)*, expanded back to the channel width, and passed through a **sigmoid ($\sigma$)** to produce a multiplicative score between `0` and `1` for each channel:

$$\text{mean} \longrightarrow \text{Linear}_{\text{reduce}} \longrightarrow \text{GELU} \longrightarrow \text{Linear}_{\text{expand}} \longrightarrow \sigma \longrightarrow (\odot)$$

Intuitively, **the SE gate budgets attention between channels**—letting the network dynamically amplify the channels that matter for the current scene and dial down the ones that do not.

### 1.4 The Siamese Voxel CNN Pipeline
To keep parameter count small and share spatial understanding across scales, all 3 concentric LOD shells are **folded into the batch dimension** and passed through the **exact same Siamese CNN weights** (`470,944` trainable parameters):

1. **CoordConv 3D:** `(N, 16³, 16) → (N, 16³, 19)`
2. **Stem (`2³` stride-2 Conv3D + LayerNorm):** `(N, 16³, 19) → (N, 8³, 64)` — performs volumetric compression while lifting the 19 raw channels into 64 learned local geometric features.
3. **Stage 1:** `2 × ConvNeXt3DSEBlock(64)`
4. **3D Downsample Conv (`2³` stride-2 Conv3D + LayerNorm):** `(N, 8³, 64) → (N, 4³, 128)`
5. **Stage 2:** `2 × ConvNeXt3DSEBlock(128)`
6. **3D Projection (`1³` Conv3D):** `(N, 4³, 128) → (N, 4³, 256)`
7. **Batch Reshape & Concat:** Each shell flattens to `4³ = 64` spatial tokens of dimension `256`. Across 3 shells, every observation yields **`192` tokens (`B, 192, 256`)**.

---

## 2. Stage 1A — Spatial JEPA: Learning Meaning Without Reconstructing Voxels

### 2.1 Why JEPA Instead of Generative Models?
Given a scene, a **generative architecture** (like a voxel autoencoder or MAE) tries to reproduce every single pixel or voxel in exact detail. That forces the model to spend capacity guessing surface-level specifics that may be completely irrelevant to reasoning or navigation.

**JEPA** flips the objective: instead of predicting raw voxels, it predicts **latent embeddings**—learning *meaning* and structure that can be reused internally by downstream tasks.

### 2.2 Teacher–Student Masked Prediction
```mermaid
flowchart LR
    S["3 Concentric Shells<br/>(3 × 16³ × 16)"] --> C["CoordConv 3D +<br/>Siamese 3D ConvNeXt"]
    C --> T["192 Tokens<br/>(64 per shell)"]
    T --> M["Mask 4 of 8 disjoint<br/>2³ blocks per shell"]
    M --> ST["Student (Context Encoder)<br/>96 visible tokens only"]
    T --> TE["Teacher (Target Encoder / EMA)<br/>all 192 tokens"]
    ST --> P["Predictor (2L Pre-LN Transformer)<br/>96 visible + 96 [MASK] tokens"]
    P --> L["Smooth L1 Loss<br/>(graded ONLY on the 96 hidden tokens)"]
    TE --> L
```

1. **Context Encoder (Student):** Looks **only** at the visible regions of the scene—the masked tokens are literally dropped before entering the Transformer blocks.
2. **Target Encoder (Teacher):** Looks at the **entire unmasked picture** and turns it into ground-truth target embeddings.
3. **Predictor:** A lightweight **2-layer Pre-LN Transformer** (`1,001,920` parameters; *corrected from draft note "a really small linear"*) takes the student's **96 visible outputs**, inserts **96 `[MASK]` tokens** into the hidden spots, and predicts the latent embeddings of those 96 hidden regions.

The prediction loss **grades only the 96 hidden guesses** against the teacher's corresponding 96 embeddings.

### 2.3 Why Block Masking (`2³` Blocks)?
Each shell's `4 × 4 × 4` token grid is split into **8 disjoint `2 × 2 × 2` blocks**. We mask **4 blocks (`32` tokens) per shell**, leaving the other 4 blocks visible (`96` visible, `96` masked total).

- Masking whole `2³` regions prevents the model from "cheating" trivially by interpolating from immediate adjacent neighbors. Because of the ConvNeXt receptive field, the student still gets a tiny boundary hint—just *much less* than with single-token masking.
- At the same time, we *do* encourage the intended shortcut: **cross-LOD correspondence**, where predicting a hidden region at one scale can benefit from seeing the same area at another resolution.

### 2.4 Representation Collapse & VICReg
If the loss only tried to make the student match the teacher, both networks could converge to outputting the **exact same constant vector** for every input. The loss would hit zero—and the representation would be completely useless (**representation collapse**).

**VICReg (Variance–Invariance–Covariance Regularization)** counters collapse with three terms (`train/losses.py`):
- **Invariance (`Smooth L1`):** Pulls the predictor's hidden embeddings toward the teacher's embeddings.
- **Variance (`var_loss`):** Penalizes any embedding channel whose standard deviation drops below `1.0`.
- **Covariance (`cov_loss`):** Computes the covariance matrix across embedding dimensions and penalizes off-diagonal correlations so different dimensions capture distinct information.

$$\mathcal{L}_{\text{Spatial}} = \text{SmoothL1}(\text{pred},\; \text{teacher}) + \alpha \cdot \mathcal{L}_{\text{var}}(\text{context}) + \beta \cdot \mathcal{L}_{\text{cov}}(\text{context})$$

*(Repository defaults: $\alpha = 0.1$, $\beta = 0.04$.)*

### 2.5 Exponential Moving Average (EMA)
The teacher is not updated by backpropagation. Instead, it tracks the student through an **Exponential Moving Average (EMA)**—a weighted running average that prioritizes recent weights and gradually forgets old ones without storing history:

$$\theta_{\text{ema}}^{(t)} = m \cdot \theta_{\text{ema}}^{(t-1)} + (1 - m) \cdot \theta^{(t)}$$

Both student and teacher start with identical weights; the only difference is what inputs they see. At $m = 0.996$, the teacher keeps **`99.6%`** of its previous weights and mixes in **`0.4%`** of the student's latest weights. In the actual training schedule (`docs/TRAIN_CONTRACT.md`), $m$ smoothly follows a **cosine ramp from `0.996 → 1.0`** over training.

---

## 3. Stage 1B — Temporal JEPA: Teaching Physics, Shifts, and Motion

Once the spatial encoder understands *what is in a scene*, **Stage 1B** teaches the model **temporal physics, ego-motion shifts, and changes in direction**. *(Future direction flagged in the notes: **V2 Idea — Spatial DNC**.)*

The temporal module (`DualLSTMTemporalIntegrator`, `807,564` parameters in `models/temporal_lstm.py`) consists of **5 core parts**:

1. **`192 → 24` Memory Slot Compression:** Running a separate recurrent memory cell on every single one of the `192` tokens would be too slow. A **`2 × 2 × 2` spatial mean pooling** per shell compresses each `4³` grid into `8` coarse slots, forming **`24` coarse 3D memory slots** total.
2. **Ego-Motion Shifting:** The 3D memory grid is always centered on the agent. Before updating memory at each step, we physically slide the old memory grid **backward** by how far the agent moved (`Δpos / (8.0 × scale)`). Because movement is usually a fraction of a slot, **trilinear interpolation** computes a weighted average between neighboring memory slots based on that fractional displacement.
3. **Two Memories (Dual-LSTM):**
   - **Spatial LSTM** (`hidden = 192`): Remembers *what is where* inside the 24 coarse 3D slots over time.
   - **State LSTM** (`input = 12`, `hidden = 64`): Remembers *what the agent's body is doing* (proprioceptive state).
4. **Context Cross-Attention:** The State LSTM projects the agent's body state into a **Query** token and scans the 24 spatial memory slots (**Keys/Values**) to pull out whichever regions matter for the downstream task.
5. **JEPA Future Prediction:** The fused context is concatenated with the action the agent took and passed through a small MLP to predict the next moment's pooled world embedding.

Training runs in two phases (`docs/TRAIN_CONTRACT.md`):
- **Phase 1 (15 epochs):** Freeze the Stage 1A spatial backbone; train only the Dual-LSTM integrator.
- **Phase 2 (25 epochs):** Unfreeze only the top 2 Transformer blocks of the context encoder at `0.1×` learning rate (`3e-5`), anchored by the Stage 1A spatial loss.

> **Training Loss Summary (`checkpoints/m1_full_temporal/metrics.jsonl`):**
> - **Phase 1 Epoch 1 → Epoch 15:** `train_loss` `0.945 → 0.668`, `val_loss` `0.838 → 0.718`, `rollout_l1` `0.366 → 0.131`, `idm_loss` `2.470 → 2.193`, `RankMe` `32.38 → 47.76`.
> - **Phase 2 Epoch 1 → Epoch 25:** `train_loss` `0.680 → 0.624`, `idm_loss` `2.161 → 1.586`, `RankMe` `48.75 → 66.09`, while **`val_loss` rose from `0.697` (best at Phase 2 Epoch 2) to `0.837`** and `rollout_l1` crept up from `0.127 → 0.173` (classic late-phase overfitting).
> - `[TO BE ADDED: Standalone Stage 1A spatial training loss curve/plot if you want to embed it here.]`

---

## 4. How We Tested Whether It Actually Worked

*(Note from notebook: **Hazard AUROC** is intentionally **removed**—it turned out to be degenerate under single-class test splits with `0` positive hazard frames in the 100-episode test split.)*

### 4.1 Representation Health — RankMe
**RankMe** measures how many of the embedding dimensions are *actually being used*, computed via the entropy of the embedding matrix's singular values. For the 256-D spatial encoder, the scale runs from **`1` (complete collapse)** to **`256` (all dimensions used equally)**.

From `results/revision_diagnostics.json` (audited on the same validation batch of 300 frames):

| Representation | Shape | RankMe |
| :--- | :---: | :---: |
| Post-ConvNeXt tokens | `(57600, 256)` | **87.08** |
| Post-Transformer tokens | `(57600, 256)` | **249.00** |
| Mean-pooled `z` | `(300, 256)` | **26.38** |
| Dual-LSTM context `c` | `(300, 192)` | **30.48** |
| M1 concat `[z, c]` | `(300, 448)` | **34.13** |
| Stage 1B rollout (`h=1`) | `(312, 256)` | **13.55** |
| Stage 1B rollout (`h=4`) | `(312, 256)` | **11.30** |

The encoder avoids collapse remarkably well at the token level (**249 / 256** effective dimensions post-Transformer), though global pooling sharply compresses that effective rank (`26.38`).

### 4.2 Linear Probe $R^2$
Can a simple linear model read continuous physical values straight out of the frozen embeddings? From `results/revision_diagnostics.json` (`100` episodes, `5,273` train / `1,055` test frames):
- **Goal vector $R^2$:** `M2` = **`-0.629`**, `M1` = **`-0.594`**
- **Velocity $R^2$:** `M2` = **`-0.034`**, `M1` = **`-0.001`** *(mean cosine similarity improves from `0.003` → `0.249` with M1)*
- **Beacon pooling probe** (`30` episodes): Mean-pooling loses directional signal badly (`R² = -3.512`), while **max-pooling** recovers substantially more (`R² = -0.498`).

> `[TO BE ADDED: Interpretation / takeaway sentence for why raw linear probes struggle on globally pooled embeddings vs. per-token features.]`

### 4.3 Temporal Check: Multi-Step Rollout & Sanity Controls
To check whether M1 genuinely models dynamics instead of repeating the last frame, we compare multi-step rollouts (`h = 1, 2, 4, 8`) using:
- **L1 Error:** Captures both **direction and magnitude** of prediction error.
- **Cosine Similarity:** Captures **direction only**.

From `results/temporal_dynamics_ablation.json`:

| Variant | L1 (`h=1`) | Cos (`h=1`) | L1 (`h=4`) | Cos (`h=4`) | L1 (`h=8`) | Cos (`h=8`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1 (True Actions, Shift ON)** | **0.2107** | 0.9636 | **0.2387** | 0.9514 | **0.2642** | 0.9410 |
| **Static Persistence** *(guesses nothing changed)* | 0.6162 | 0.9661 | 0.6235 | 0.9339 | 0.6313 | 0.9022 |
| **Shuffled Actions Control** | 0.2104 | 0.9637 | 0.2387 | 0.9514 | 0.2639 | 0.9410 |
| **Ego-Shift OFF Ablation** | 0.2120 | 0.9634 | 0.2404 | 0.9508 | 0.2668 | 0.9398 |

Three honest conclusions fall right out of that table:
1. **Static Persistence gets crushed on L1 (`0.616 → 0.631` vs. `0.211 → 0.264`):** M1 *definitely* models motion rather than just copying the current embedding.
2. **Ego-Shift OFF barely budges error (`0.2107 → 0.2120` at `h=1`, `0.2642 → 0.2668` at `h=8`):** Turning off the 3D memory shift barely changed rollout accuracy under these evaluations—even though the model was trained *with* ego-shift active.
3. **Shuffled Actions produces virtually identical error (`0.2104` vs. `0.2107`):** Initially, this raised a red flag: *is data leaking into the State LSTM, letting the model infer its own actions without relying on the action vector?*

### 4.4 The Inverse Dynamics Model (IDM) Check
To test that leakage hypothesis, the **Inverse Dynamics Model** looks at the *before* and *after* embeddings and tries to guess which of the **12 discrete actions** happened in between:
- **Random chance:** **`8.33%`** (`1 / 12`)
- **M1 IDM Top-1 accuracy:** **`20.29%`** (`~20%`)

This nuanced result **pushed back against the extreme leakage explanation**: the model cannot accurately reconstruct every action just by looking at the state transition alone, though it *can* recover roughly `2.4×` chance signal about what it was doing. Meanwhile, the separate counterfactual action test (`results/revision_diagnostics.json`) confirmed that changing the action vector produces only a small shift in predicted latents relative to natural motion (~`10.5%` at `h=1`, `6.9%` at `h=4`, `5.9%` at `h=8`).

### 4.5 "Can It Actually Navigate?" (Closed-Loop RL — With Formulas)

#### Success Rate (`SR %`)

$$\text{SR} = \frac{100}{N} \sum_{e=1}^{N} S_e \quad (S_e \in \{0, 1\})$$

- **Question it asks:** What % of episodes reached *every single* waypoint?
- **Catch:** All-or-nothing. Getting 4 out of 5 waypoints still counts as `0%`. Also noisy when `N = 20` (1 episode = `5%`).

#### SPL (Success weighted by Path Length)

$$\text{SPL} = \frac{1}{N} \sum_{e=1}^{N} S_e \cdot \frac{L_e}{\max(P_e, L_e)}$$

- **Variables:** $S_e$ = succeeded (`0` or `1`), $L_e$ = shortest possible path length, $P_e$ = actual path length traveled.
- **Question it asks:** Did it succeed without wandering around?
- **Scale:** `0.0` (failed) to `1.0` (succeeded along the exact shortest path). Walking `2×` too far scores `0.5`.

#### CHNS (Complexity- & Horizon-Weighted Navigation Score)

$$\text{CHNS} = 100 \cdot \frac{\sum_{e,k} \mathbb{I}[\text{reached}_{e,k}]\, w_{e,k}\, m_{e,k}\, \eta_{e,k}}{\sum_{e,k} w_{e,k}\, m_{e,k}}$$

- **Complexity weight:** $w_{e,k} = L_{e,k}$ — longer legs count more.
- **Horizon weight:** $m_{e,k} = 1 + 0.5 \cdot \frac{k - 1}{\max(K_e - 1, 1)}$ — ramps linearly from `1.0` (leg 1) to `1.5` (last leg) so later waypoints are worth more.
- **Leg efficiency:** $\eta_{e,k} = \min\!\left(1,\; \frac{L_{e,k}}{\max(P_{e,k}, L_{e,k})}\right)$ — same straight-path ratio as SPL.
- **Question it asks:** Across multi-target tasks, how much progress did it make per leg, weighted by difficulty?
- **Scale:** `0` to `100`, giving partial credit for reaching `3/5` or `4/5` waypoints (fixing SR/SPL's all-or-nothing problem!).

#### Per-Step RL Reward (`MinecraftNavEnv`)

$$r_t = -0.02 + 0.25(d_{t-1} - d_t) + 0.05(\cos \theta_t - \cos \theta_{t-1}) + r_{\text{event}}$$

- **Plain English:** Small time cost (`-0.02`/tick), reward for moving closer (`+0.25` per block), tiny nudge for facing the target (`+0.05 × Δcos`), plus event bonuses/penalties: **`+10.0`** waypoint reached, **`-0.15`** wall bump, **`-3.0`** fatal fall, **`-5.0`** hazard or void.

#### Supporting RL Metrics
- **Hazard Rate (`Haz %`, ↓):** % of episodes ending in lava/fall/void.
- **Waypoint Completion % (↑):** Total waypoints reached ÷ total spawned.
- **Compass Visible %:** Confirms how often `goal_vec` was unoccluded (`100%` on RL1, `~50%` on RL2, `0%` on RL3/RL4-Beacon).

### 4.6 "How Fast and Cheap Is It?" (Efficiency & Gating)

#### `MFLOPs / step` (↓)
- **Question it asks:** How much raw math (millions of floating-point ops) runs per tick?
- **Reference:** Full dense `M2` = **`1,770` MFLOPs** (`64³` volume) vs. uniform `32³` `B4` = **`5,419` MFLOPs** (**`3.06×` cheaper** for **`8×` the volume**).

#### `Skip %` (↑) & Latency (`ms/step`, ↓)
- **`Skip %`:** How often Event-Driven Gating skipped running the Transformer because the world didn't change enough (`> τ_gate`).
- **Latency:** Actual wall-clock milliseconds per step on CPU.

#### Latent Cosine Similarity (`Lat. Cos.`, ↑)
- **Question it asks:** When we skip computations to go faster, how close is the cached embedding to the full unskipped answer?
- **Example:** At `τ_gate = 0.05`, we skip **`75.8%`** of calls while staying **`97.2%` aligned (`0.972`)** with the full model.

---

## 5. The Surprising Result: Why M1 (LSTM) Underperformed M2 (Static Spatial JEPA)

### 5.1 Markovianness of the Tests
The single biggest theoretical takeaway from the experiments comes down to **Markovianness**:
- A task or evaluation is **Markovian** when the **current observation alone** contains everything needed to predict or act well—meaning past memory, ego-motion shifting, and long-horizon history provide **no extra signal**.
- A task is **non-Markovian** when **key information is hidden from the current frame** and must be inferred over longer horizons.

### 5.2 All World Tests—Including `RL3 Beacon`—Turned Out to Be Markovian
Comparing `M2` (static Spatial JEPA) vs. `M1` (Dual-LSTM Temporal JEPA) and `B0` (blind compass baseline) across **`n = 100` episodes per cell** (`results/revision_nav_n100_summary.json`):

| Evaluation World / Task | `B0` (Blind) SR | `M2` (Static JEPA) SR | `M1` (Dual-LSTM) SR | Winner |
| :--- | :---: | :---: | :---: | :---: |
| **RL1 (Baked Regions)** | 55.0% (`0.547` SPL) | **73.0%** (`0.690` SPL) | 52.0% (`0.395` SPL) | **M2** (+21.0 pp) |
| **Dripstone Caves** | 51.0% (`0.510` SPL) | **56.0%** (`0.542` SPL) | 30.0% (`0.196` SPL) | **M2** (+26.0 pp) |
| **Forest Biome** | **63.0%** (`0.629` SPL) | 60.0% (`0.554` SPL) | 42.0% (`0.338` SPL) | **B0 / M2** (+18.0 pp vs M1) |
| **Lush Caves** | 46.0% (`0.459` SPL) | **73.0%** (`0.679` SPL) | 39.0% (`0.231` SPL) | **M2** (+34.0 pp) |
| **Stony Peaks** | 60.0% (`0.599` SPL) | **75.0%** (`0.698` SPL) | 63.0% (`0.363` SPL) | **M2** (+12.0 pp) |
| **RL3 Beacon** *(also Markovian)* | — | 9.0% (`0.090` SPL) | **17.0%** (`0.147` SPL) | **M1** (+8.0 pp) |

On all 4 Markovian worlds (and RL1), **M2 beat M1 everywhere**—showing that adding LSTM memory offered little to no advantage and **actually degraded the model** (extra parameters, noisier optimization, and no real non-Markovian payoff).

And in the end, **even `RL3 Beacon` turned out to be Markovian**: the reason `M1` (`17.0%`) outperformed `M2` (`9.0%`) there was *not* because the task required long-horizon temporal memory. Instead, **the LSTM provided extra signal pathway for the waypoint channel to pass through during max pooling**, which helped the `M1` model pick up the beacon signal more easily than `M2`.

---

## 6. Future Directions

The experiments above exposed clear structural limits in the current V1 pipeline—especially global mean-pooling dilution, coarse LSTM slot compression, and the Markovian nature of our current evaluation worlds. Four concrete directions guide where Squared Sense goes next:

### 6.1 Persistent Read/Write Spatial Memory Heads (Replacing the LSTM)
Compressing `192` spatial tokens into `24` coarse Dual-LSTM slots (`2 × 2 × 2` mean-pooling) and passing them through recurrent gates blurs fine geometry and dilutes sparse signals over time. Instead of forcing spatial history through an LSTM's hidden state, V2 explores **persistent, addressable Read/Write Memory Heads** (inspired by Differentiable Neural Computers / Spatial DNCs):
- **Preserving Form and Signal:** Rather than overwriting a fixed recurrent vector every tick, write heads explicitly store and update discrete spatial feature slots (e.g., a hazard, landmark, or occluded waypoint) while read heads query them via content and coordinate addressing.
- **No Forced Decay:** Sparse 1-block cues (like Channel-8 beacons or lava edges) can persist cleanly in memory without being washed out by repeated gating or spatial averaging.

### 6.2 Live-Agent Deployment
All closed-loop evaluations in V1 ran over baked offline Anvil regions with deterministic stepping. Moving Squared Sense onto a **live Minecraft client** (via a lightweight mod/bridge) introduces real-world systems challenges that offline sims hide: asynchronous tick jitter, dynamic entities (mobs, falling blocks, flowing liquids), real-time chunk loading, and variable action latency. Running the Hybrid Safety Gate on a live agent is the true stress test for 5 Hz CPU-only control.

### 6.3 Wider Worlds & Dedicated Hazard Benchmark Suites
Training on a single Minecraft world and testing on general biomes left most tasks solvable by reactive, Markovian policies. To properly evaluate both perception and memory, we need:
- **Broader World Diversity:** Pretraining across a wide distribution of biomes, caves, vertical cliffs, and man-made structures so the multi-LOD encoder generalizes across radically different geometries.
- **Purpose-Built Benchmark Worlds:** Handcrafted obstacle courses with dense 1-block hazards, traps, multi-room occlusions, and **truly non-Markovian navigation tasks** (where goals or hazards vanish from all three voxel shells for dozens of ticks)—giving persistent spatial memory a real reason to exist.

### 6.4 Bridging Scientific Machine Learning (SciML) and Physical Agents
Looking further ahead, Squared Sense's multi-LOD voxel encoder does not have to stay confined to Minecraft—it can serve as a general **3D perception engine** for physical and simulated embodied agents, opening a direct bridge to **SciML**:
- **Continuous-Time & Physics-Informed Dynamics:** Replacing discrete-tick MLP/LSTM rollouts with Neural ODEs or Physics-Informed latent dynamics so the world model respects conservation laws, gravity, and continuous kinematics rather than overfitting to a fixed 5 Hz step size.
- **Multi-Scale Neural Operators:** Because the three concentric LOD shells already form a multi-resolution 3D grid, pairing them with spectral/operator layers (such as Fourier Neural Operators) could allow an agent to reason over continuous physical fields—like fluid flow, heat, or deformable terrain—in real time.
