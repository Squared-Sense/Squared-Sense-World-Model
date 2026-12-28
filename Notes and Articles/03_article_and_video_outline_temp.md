# Temporary Working Outline — Theory Article & Video Script Flow

> Staging file connecting your handwritten notes (`02_corrected_notes_and_repo_mapping.md`) to the two deliverables we'll build next:
> 1. **Fully-fledged Theory & Research Article Page**
> 2. **Video Content Generation Documentation Flow** (scenes + script flow)

---

## Proposed Article Arc (Grounded in Your Notes)

1. **Hook / Core Question:** Why build a latent 3D world model for Minecraft instead of predicting pixels/voxels?
2. **How the Model Sees (Spatial Encoding):**
   - Multi-LOD concentric voxel shells (3 × 16³ × 16)
   - CoordConv 3D (location awareness)
   - Siamese 3D ConvNeXt + Depthwise conv + SE Gate (channel attention budgeting)
   - Stem → Downsample → Projection → 192 tokens
3. **How It Learns Meaning (Stage 1A: Spatial JEPA):**
   - Generative vs. JEPA
   - Teacher–Student masking (2³ blocks, 96 visible / 96 masked)
   - Representation collapse, VICReg, and EMA (`0.996 → 1.0`)
4. **How It Tries to Remember (Stage 1B: Temporal JEPA & Dual-LSTM):**
   - `192 → 24` memory slot compression
   - Ego-motion shifting (trilinear interpolation)
   - Spatial LSTM + State LSTM + Context Cross-Attention + Action-conditioned predictor
5. **How We Tested Whether It Actually Worked (Diagnostics & Controls):**
   - RankMe (1 → 256), Linear Probe $R^2$ *(Hazard AUROC removed)*
   - Multi-step rollout (L1, Cosine, Static Persistence)
   - Ego-shift ablation, Shuffled Actions control, and the ~20% IDM sanity check
6. **The Surprising Result — Markovianness:**
   - Why M2 beat M1 across all 4 tests
   - What Markovian vs. non-Markovian means in practice
   - Future direction: *V2 idea — Spatial DNC* & truly non-Markovian benchmarks

---

## Proposed Video Content Generation Flow (High-Level)

- **Scene 1:** The problem with pixel/voxel prediction (generative waste vs. latent meaning)
- **Scene 2:** Inside a voxel shell — CoordConv 3D + Siamese ConvNeXt + SE Gate visual
- **Scene 3:** Teacher–Student masking & the 192-token JEPA game
- **Scene 4:** Preventing collapse — VICReg & EMA moving teacher
- **Scene 5:** Giving the agent memory — 24 slots, ego-motion shift, Dual-LSTM & cross-attention
- **Scene 6:** Putting the model on trial — RankMe, rollouts, shuffled actions & IDM reveal
- **Scene 7:** The twist — Markovian tasks & why M2 beat M1
- **Scene 8:** What's next (Spatial DNC / non-Markovian worlds)
