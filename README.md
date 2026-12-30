# Squared Sense World Model

**Accepted at IRIS 2027 (Springer Nature, LNEE)**

A multi-LOD 3D Joint-Embedding Predictive Architecture (JEPA) and ego-motion-compensated Dual-LSTM framework for embodied 3D voxel navigation in Minecraft, implemented in **JAX**, **Flax NNX**, and **Optax**.

[![Project Page](https://img.shields.io/badge/Project%20Page-GitHub%20Pages-111418?style=flat-square)](https://squared-sense.github.io/Squared-Sense-World-Model/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(10%20pp.)-111418?style=flat-square)](paper/squared_sense_revised.pdf)
[![DOI](https://img.shields.io/badge/DOI-10.13140%2FRG.2.2.15922.85446-blue?style=flat-square)](https://doi.org/10.13140/RG.2.2.15922.85446)
[![Research Article](https://img.shields.io/badge/Deep%20Dive-Research%20Article-2ea44f?style=flat-square)](Notes%20and%20Articles/SQUARED_SENSE_RESEARCH_ARTICLE.md)

---

## Why Squared Sense?

Most 3D world models try to reconstruct every voxel in full detail — wasting compute on surface specifics that rarely help an agent decide where to go. **Squared Sense** flips the objective: instead of reconstructing raw geometry, it predicts *meaning* directly in latent space using a **Spatial JEPA** regularized with **VICReg**, over **three concentric `16 × 16 × 16 × 16` multi-LOD voxel shells**:

- **LOD-0 (`1×`, `16³` blocks):** Fine local obstacles and hazards right around the agent (`[-8,+7] × [-6,+9] × [-2,+13]` at `0°` pitch).
- **LOD-1 (`2×`, `32³` blocks):** Mid-range structure and corridors.
- **LOD-2 (`4×`, `64³` blocks):** Coarse distant layout and landmarks — covering **`8×` the volume** of a uniform `32³` grid (`B4`) at **`3.1×` fewer FLOPs** and **`5.0×` faster** dense CPU inference.

At inference, a zero-parameter **Event-Driven Hybrid Safety Gate** caches unchanged shells to keep mean end-to-end CPU control within a **`200 ms` (`5 Hz`)** budget while preserving single-block trigger recall on max-pooled safety channels.

---

## Architecture Overview

![Squared Sense Architecture Overview](docs/assets/fig_architecture_overview.png)

*End-to-end pipeline with tensor shapes and matched `N=300` RankMe values on the same validation frames (full `57,600`-token RankMe: ConvNeXt `87.1`, Transformer `249.0`). **M2** uses the static perception branch (`259-D` policy input); **M1** adds the Dual-LSTM integrator (`451-D`) over the same frozen spatial backbone. Dashed blocks are training-only.*

### How the Encoder Works
1. **CoordConv 3D:** Appends normalized `(x, y, z)` coordinates in `[-1, +1]` to every voxel (`16 → 19` channels) so shared convolutions remain location-aware.
2. **Siamese 3D ConvNeXt + SE:** All three shells share one `470K`-parameter 3D ConvNeXt stem with **depthwise `3×3×3` convolutions**, LayerNorm, GELU MLPs, and **Squeeze-and-Excitation (SE)** channel gating, producing `64` tokens per shell (`192 × 256` total).
3. **Stage 1A — Spatial JEPA (`VICReg` + `EMA`):** Masks half of the `2³` token blocks per shell (plus cross-scale masking, `p=0.3`). A 4-layer Pre-LN Transformer encodes visible tokens, a 2-layer predictor estimates masked latents against a stop-gradient **EMA teacher** (`m: 0.996 → 1.0`), and **VICReg** prevents collapse via variance and covariance penalties.
4. **Stage 1B — Dual-LSTM Temporal State Integrator (`M1`):** Compresses `192 → 24` coarse spatial slots (`3 × 2³`), compensates for ego-motion via trilinear interpolation (`Δp / (8 · s_l)`), updates a Spatial LSTM (`192-D`) and State LSTM (`64-D`), and fuses them via query cross-attention.

### Model Variants

| Model | Description | Trainable Params | Inference Params | Dense MFLOPs/step |
| :--- | :--- | :---: | :---: | :---: |
| **`M1` (`m1_full`)** | Multi-LOD Spatial JEPA + Dual-LSTM Integrator (`448`-D feat) | 5,457,132 | 4,455,212 | 1,791.3 |
| **`M2` (`m2_static`)** | Shared multi-LOD backbone without Dual-LSTM (`256`-D feat) | 4,649,568 | 3,647,648 | 1,770.1 |
| **`B0` (`b0_blind`)** | Blind compass-only PPO baseline (`3`-D `goal_vec` only) | 0 (`18.7K` head) | 0 (`18.7K` head) | 0.0 |
| **`B1` (`b1_lod0`)** | Single-LOD JEPA on LOD-0 (`1×`, 64 tokens, `256`-D) | 4,648,672 | 3,647,136 | 555.2 |
| **`B2` (`b2_lod2`)** | Single-LOD JEPA on LOD-2 (`4×`, 64 tokens, `256`-D) | 4,648,672 | 3,647,136 | 555.2 |
| **`B3` (`b3_mae`)** | Generative 3D-MAE (multi-LOD encoder + 3D decoder) | 4,797,792 | 3,647,648 | 1,770.1 |
| **`B4` (`uniform32`)** | Uniform `32³` 3D JEPA (`1×`, 512 tokens, `32³` span) | — | 3,760,000 | 5,420.0 |

*(Note: `M1` and `M2` share the same frozen `checkpoints/spatial_finetuned_best.pkl` backbone from Stage 1B Phase 2, making `M1` vs. `M2` a controlled ablation of the Dual-LSTM branch at policy/inference time.)*

---

## Key Results (`N = 100` episodes / cell, seed 42)

### Closed-Loop Navigation & Zero-Shot Cross-Biome Generalization

| Task / Biome | `B0` Blind (SR / Steps) | `M2₃₉₀` Primary (SR / Steps) | `M1` LSTM (SR / Steps) | `M2₃₉₀` vs. `B0` (Fisher's exact) |
| :--- | :---: | :---: | :---: | :--- |
| **RL1** (In-Dist.) | 55.0% / 110.0 | **68.0%** / 79.1 | 52.0% / 108.5 | +13 pp (`p = 0.081`), −28% steps |
| **Dripstone Caves** (0-shot) | 51.0% / 122.2 | **65.0%** / 82.4 | 30.0% / 162.0 | +14 pp (`p = 0.062`), −33% steps |
| **Forest Biome** (0-shot) | 63.0% / 95.5 | **65.0%** / 92.5 | 42.0% / 134.2 | +2 pp (`p = 0.88`), −3% steps |
| **Lush Caves** (0-shot) | 46.0% / 137.1 | **69.0%** / 76.5 | 39.0% / 144.2 | **+23 pp (`p = 0.0016`)**, −44% steps |
| **Stony Peaks** (0-shot) | 60.0% / 102.9 | **71.0%** / 81.2 | 63.0% / 97.0 | +11 pp (`p = 0.14`), −21% steps |
| **Pooled 4 Biomes (`N=400`)** | **55.0%** / 114.5 | **67.5%** / 83.1 | **43.5%** / 134.4 | **+12.5 pp (`p = 3.7×10⁻⁴`)**, **−27% steps** |

- **Additional checks:** `RL1` with **Hybrid Safety Gate (`τ=0.05`)** preserves exact dense SR/SPL/steps while skipping **`84.4%`** of Transformer calls on `M2` (`275.5` MFLOPs) and **`50.0%`** on `M1` (`906.1` MFLOPs). On `RL2` (5 targets, 50% occlusion), `M2` scores **`25.0%`** vs. `M1` `2.0%` (`p = 1.3×10⁻⁶`). On `RL3-Beacon` (100% occlusion), `M1` scores `17.0%` vs. `M2` `9.0%` (`p = 0.140`, non-significant).
- **Curriculum note:** Active distance curriculum during eval advanced stronger `M2₃₉₀` runs to Stages 1–2 (`6–24` blocks), resulting in lower pooled mean SPL (`0.491` vs. `0.549` for `B0`) alongside higher SR and fewer steps. Secondary early-peak `M2` (BC + 3 updates) reached `73.0%` RL1 and `66.0%` pooled unseen (`0.618` SPL).

### CPU Latency, Gating & Diagnostics

![Steady-State CPU Latency and Mean-Only Gating Pareto Frontier](docs/assets/fig_systems_pareto.png)

*(a) Steady-state CPU end-to-end latency (`batch=1`, 20 warmup → 200 timed steps) with connected `p50–p95` whiskers against the `200 ms` (`5 Hz`) mean budget. (b) Mean-only gating Pareto frontier (`M1`, `N=20`, seed 1000).*

- **Hybrid Safety Gate CPU Latency (`τ=0.05`):** Meets the `5 Hz` *mean* budget on CPU at **`162.4 ms`** (`M2`, paired `p95 = 343.2 ms`) and **`187.9 ms`** (`M1`, paired `p95 = 377.2 ms`), vs. `268.3–290.5 ms` dense and `1,010.8 ms` for uniform `32³` `B4`.
- **Synthetic 1-Block Gate-Trigger Test:** Injecting single-voxel edits into `200` real LOD-0 pairs shows mean-only gating misses sparse perturbations (`0.0%` stationary / `8.5%` moving at `τ=0.05`), whereas the Hybrid Safety Gate achieves **`99.5%–100.0%`** trigger recall on max-pooled Ch. 2 (Hazard) and Ch. 12 (Lethal Drop). *This is a unit-level gate-sensitivity test, not closed-loop real-world lava avoidance.*
- **What actually happened (key scientific takeaways):**
  1. **Mean-Pool Bottleneck (`208.8 → 26.4 / 256`):** At matched `N=300` RankMe, VICReg preserves `81.6%` of active dimensions after the Transformer (`249.0` full); averaging `192 → 1` tokens drops rank by **`−87.4%`**. Swapping to **max-pooling** on the *frozen* Transformer tokens cuts Ch. 8 beacon error from `MAE 6.92 → 4.34` blocks (`4.24` per-shell max+mean).
  2. **Markovian Observability:** Because the `64³` multi-LOD view already exposes local and distant geometry, adding a `192-D` Dual-LSTM adds optimization variance on Markovian tasks (`M1` trails blind `B0` pooled: `43.5%` vs. `55.0%`, `p = 0.00145`).
  3. **Passive State Integrator:** Counterfactual rollouts across all 12 actions diverge by only `5.9%–10.5%` of natural motion (true/shuffled/zero actions yield identical `L1 = 0.201–0.245`), confirming Stage 1B acts as a short-horizon state integrator rather than a causal action-conditioned simulator.

For the full intuitive walkthrough of the theory and training diagnostics, see [**`Notes and Articles/SQUARED_SENSE_RESEARCH_ARTICLE.md`**](Notes%20and%20Articles/SQUARED_SENSE_RESEARCH_ARTICLE.md).

---

## Quickstart

### 1. Run Unit & Integration Tests
```bash
uv run pytest -v
```

### 2. Pre-Training (Stage 1A, Baselines, Stage 1B)
```bash
# Stage 1A: Multi-LOD Spatial JEPA (M2)
uv run python -m train.train_spatial_jepa --region_dir data/baked_regions --save_dir checkpoints/m2_spatial_jepa

# Baselines: B1 (LOD-0), B2 (LOD-2), B3 (3D-MAE)
uv run python -m train.train_baselines --model b1_lod0 --region_dir data/baked_regions
uv run python -m train.train_baselines --model b2_lod2 --region_dir data/baked_regions
uv run python -m train.train_baselines --model b3_mae --region_dir data/baked_regions

# Stage 1B: Dual-LSTM Temporal Integrator (M1)
uv run python -m train.train_temporal_jepa --spatial_ckpt checkpoints/m2_spatial_jepa/best.pkl --region_dir data/baked_regions --save_dir checkpoints/m1_full_temporal
```

### 3. Frozen Diagnostics & `N = 100` Navigation Suite
```bash
# Full diagnostic suite (hardware, latency, RankMe, probes, counterfactuals, gate stress test)
uv run python -m eval.run_revision_diagnostics

# Resumable N=100 closed-loop navigation suite (95% Wilson CIs & Fisher's exact tests)
uv run python -m eval.run_revision_nav_n100 --num_episodes 100 --seed 42

# Camera-ready micro-checks (matched N=300 RankMe, Hybrid Gate CPU latency, pooled stats)
uv run python -m eval.run_camera_ready_checks
```

### 4. Rebuild Paper Figures & PDF
```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_paper.ps1 -Figures
```

---

## Documentation & Articles
- [Notes and Articles/SQUARED_SENSE_RESEARCH_ARTICLE.md](Notes%20and%20Articles/SQUARED_SENSE_RESEARCH_ARTICLE.md) — Theory, architecture, training curves, and scientific takeaways
- [docs/index.html](docs/index.html) — GitHub Pages project website source
- [paper/squared_sense_revised.pdf](paper/squared_sense_revised.pdf) — Revised 10-page IRIS 2027 (Springer LNEE) manuscript
- [docs/CONTRACT.md](docs/CONTRACT.md) — 16-channel voxel schema, LOD geometry, and data formats
- [docs/MODEL_CONTRACT.md](docs/MODEL_CONTRACT.md) — Tensor shapes and exact module parameter counts
- [docs/TRAIN_CONTRACT.md](docs/TRAIN_CONTRACT.md) — Stage 1A, Stage 1B, and baseline training specs
- [docs/EVAL_CONTRACT.md](docs/EVAL_CONTRACT.md) — Probe suite, RL1–RL4 navigation, and figure specs
- [docs/RL_BC_NAVIGATION_GUIDE.md](docs/RL_BC_NAVIGATION_GUIDE.md) — RL1/RL2 & BC warm-start guide
- [docs/MODAL_GUIDE.md](docs/MODAL_GUIDE.md) — Cloud GPU execution on Modal

---

## Citation

```bibtex
@inproceedings{mishra2027squaredsense,
  author    = {Mishra, Aryan and Sharma, Krishna},
  title     = {Squared Sense: Multi-LOD 3D Voxel Representation Learning for Embodied World Models},
  booktitle = {Proceedings of IRIS 2027 (Lecture Notes in Electrical Engineering)},
  publisher = {Springer Nature},
  year      = {2027},
  doi       = {10.13140/RG.2.2.15922.85446},
  url       = {https://doi.org/10.13140/RG.2.2.15922.85446}
}
```
