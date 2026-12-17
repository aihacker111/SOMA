# SOMA v6 Architecture

This document describes the exact SOMA v6 implementation in `soma/` and `configs/soma_v6_5m.yaml`.
For the biological philosophy and motivation (in Vietnamese), see [IDEA.md](IDEA.md).

## 1. Unified Multi-Tier Associative Forward Pass

For a token window `x` of length `T <= 1024` and prior cross-window memory `S`:

1. **Thalamus Adapter (`LanguageAdapter`).** Weight-tied token embedding in compact sensory space (`3,072 x 208`),
   radiated upward across all `8` cortical columns (`208 -> 512` via `thalamus_up`) and converged back before readout
   (`512 -> 208` via `thalamus_down`). Every cortical projection uses **anatomical cortical column wiring**:
   $$y = \text{BlockDiag}_8(x; W_{\text{col}}) + U(V^\top x)$$
   combining `8` local `64 x 64` intracortical columns with a global white-matter tract (`rank = 32` for linear
   projections, `rank = 64` for nonlinear `CorticalColumnSwiGLU`). This reduces parameter count `4x` while keeping
   full-rank `512d` streams (`head_dim = 64`) and independent 3D Newton-Schulz Muon orthogonalization per column.
2. **Sensory Dual-Tier Memory (`PlasticWorkingMemory`).** `h, S' = Memory(h, S)`:
   * **Tier-1 ($O(d)$ Linear Working Memory):** Multi-scale 3-tap causal-conv `GatedDeltaFastWeights` (`8` columns ×
     `64x64` = **`32,768` live fast-weight entries**, `4x` capacity over `d=256` at `+0` extra parameters, log-spaced
     half-lives `8..1024` tokens):
     $$W_t = \alpha_t W_{t-1} + \beta_t (v_t - \alpha_t W_{t-1} k_t) k_t^\top, \qquad o_t = W_t q_t$$
     Evaluated in exact $O(T)$ chunks (`chunk_size=64`) via float32 Schur-complement WY inversion during training/prefill,
     and exact $O(1)$ per-step recurrence during cached generation.
   * **Tier-2 ($O(e^d)$ Non-Parametric Episodic Memory):** Fine-grained Key–Value `EpisodicLSRMemory` (`ep_chunk_size=16`,
     `ep_capacity=256` slots $\approx 4,096$ tokens in **`512d`** orthogonal space outside the 5M parameter cap; expandable
     at inference with `+0` params). Separate columnar `ep_key_proj`, `ep_val_proj`, `ep_q_proj` produce unit-RMS keys and
     independent values with compact-support **Epanechnikov LSR2** and padding-safe FIFO compaction.
3. **Unified 8-Column Associative Cortex (`core_layers = 3`, looped `default_loops = 4`, train `2..6`):**
   * **Late-Loop Morphogenetic Branching (`branch_loops = 2`):** Early loops `0 .. L - branch_loops - 1` run the single
     stem cell (`K=1`, `1x` compute). For the final `branch_loops` refinement loops, the stem state branches into
     `K <= 4` differentiated cells (with bioelectric SiLU reaction-diffusion `CorticalEngine.diffuse`, private daughter
     adapters, and optional lesion self-healing).
   * **Each cortical loop** applies:
     1. Anchor re-injection: `h = Norm(z_k + sigmoid(g_anc) * Norm(x_k))`.
     2. Bioelectric reaction-diffusion across neighbours on the cell graph (when `K > 1` in branched loops).
     3. **Three unified 8-column associative layers (`core_arch="hybrid"`, `ffn_type="sandwich_mh"`):**
        * **Layer 0 ($O(T)$):** `8-Col GatedDeltaFastWeights` + `CorticalColumnSwiGLU(2560, tract=64)`.
        * **Layer 1 ($O(e^{512}) + \text{Compositional}$):** Single-layer **Forgetting Attention (FoX, ICLR 2025)**
          (`8` heads × `head_dim = 64`, separable forget gates $\log \alpha_i - \log \alpha_j$, exact $O(t)$ KV-cache) +
          daughter low-rank Q/V lenses (`rank=24`) + **8-Column Gated Hybrid LSE+LSR2 DAM** (`MHGatedDAMFFN`: `8` columns
          × `128` prototypes = **`1,024` prototypes**, **$128^8$ combinatorial states**, running in parallel with Monarch `ColSwiGLU`) modulated by each cell's
          epigenetic temperature gene $\beta_k$.
        * **Layer 2 ($O(T)$ + Private Columnar Niche):** `8-Col GatedDeltaFastWeights` +
          `CorticalColumnSwiGLU(2560, tract=64)` + daughter private **`8 × 128 = 1,024`-prototype** columnar DenseAM niche.
     4. Iterative 512d Key–Value Episodic LSR2 readout scaled by each cell's epigenetic episodic gain `ep_gain`.
     5. `z_k <- Norm(h)`.
4. **Consensus & Motor Readout (`MotorBlock`).** Cells vote per token via `alive_head` modulated by reference-centered
   shared-DAM free energy `-(E_k - mean(E)) / d_model` (clone-invariant). Consensus passes through `MotorBlock`
   (`RMSNorm -> CorticalColumnSwiGLU(1024, tract=32) -> RMSNorm`) and `LanguageAdapter.decode` (`512 -> 208 -> 3,072`).

## 2. Exact Per-Loop KV-Cache (`SOMACache`)

Because SOMA v6 replaces Prelude/Coda attention and Selective dense masks with `DeltaNet -> FoX -> DeltaNet`, full
autoregressive decoding supports **100% mathematically exact incremental caching** (`max |cached - full| < 1e-4` for
both `K=1` and `K=4`, across 16-token episodic chunk boundaries):

* **Sensory cache:** `DeltaCache` (3-tap causal conv ring buffer + $H \times D_h \times D_h$ fast-weight matrix) and
  `EpisodicCache` (in-progress 16-token chunk buffer + finalized `(K, V, valid)` FIFO bank).
* **Per-loop cortical caches:** For every loop `0 .. L-1`, Layer 0 & Layer 2 keep exact `DeltaCache` (`O(1)` step),
  and Layer 1 keeps FoX `(K_cache, V_cache, G_cum_cache)` (`O(t)` step). Only **1 attention layer** per loop needs KV
  memory.

## 3. Exact Parameter Budget (`configs/soma_v6_5m.yaml`)

| Component | K = 1 | K = 4 |
|---|---:|---:|
| Thalamus language adapter (`3,072 x 256 <-> 512`, tied) | 1,048,832 | 1,048,832 |
| Motor readout (`8-Col Monarch SwiGLU 1,024 + tract 16`) | 214,016 | 214,016 |
| Sensory memory (`8x64 Conv-DeltaNet` + `512d KV Episodic LSR2`) | 357,905 | 357,905 |
| 4-Layer 8-Column Monarch All-FoX Cortex (`4L FoX 8Q/2KV` + `4L SwiGLU 2,048` + Parallel `8x128` MH-GDAM) | 2,879,616 | 2,879,616 |
| Cortical engine + mother persona (`512d`) | 118,306 | 118,306 |
| Differentiated cells (`5` genes, `rank=10` 4L FoX lenses, `8x96=768` columnar DAM niche) | 38 | 350,366 |
| **Total trainable parameters** | **4,618,713** | **4,969,041** |
| Hard cap headroom (`param_cap = 5,000,000`) | 381,287 | 30,959 |
| Dynamic live memory (`32,768` DeltaNet fw + `256x512` KV Episodic) | 0 params | 0 params |

Every optional switch (`use_slots`, `use_step_emb`, `ouro_weight`) is off by default so **zero** untrained parameters
exist (`tests/test_organism.py::test_every_parameter_is_trained`).

## 4. Artificial Life Mechanics

* **5 Epigenetic Genes per cell (`NUM_GENES = 5`):** `[lens_gain, niche_gain, diff_gain, dam_temp_shift, ep_gain]`.
  At birth from Mother (`parent=0`), `delta[3:] = 0.0` alongside zero-initialized `d_q_up`, `d_v_up`, `d_niche_gate`
  and `d_persona`, guaranteeing exact **newborn invariance** (`max |logits_{K} - logits_{K-1}| < 1e-5`).
* **GradMax Tournament Mitosis:** Candidates receive orthogonalized morphogen DNA (`_orthogonal_candidate_dna`) and
  are ranked by `fitness + 0.10 * gradmax` on their zero-initialized output projections, breaking symmetry immediately.
* **Counterfactual RL-ATP Metabolism (`metabolize_rl`):**
  $$\text{credit}_k = \frac{1}{G}\sum_{g=1}^{G} A_g \cdot \bar{w}_{g,k}, \qquad
    \text{ATP}_k^{\text{target}} = \text{clip}\!\left(K \cdot \bar{w}_k + 0.60 \cdot K \cdot \text{credit}_k,\ 0.05,\ 2.50\right)$$
  Cells active on winning rollouts ($A_g > 0$) gain ATP; cells active on failing rollouts ($A_g < 0$) lose ATP.
* **Darwinian Apoptosis:** During `45%..80%` of evolution, artificial `alive_bias` balancing is disabled. If the weakest
  daughter falls below `16%` of fair share **or** `ATP < 0.25`, it dies and is reborn from the highest-ATP donor with
  fresh optimizer moments (`forget_cell`).

## 5. Two-Stage Living Training Pipeline

1. **Stage 1 — Embryo Pretrain + Cold-Start Imprinting (`main.py pretrain`, `K=1`):**
   * Hybrid Muon + AdamW pretraining on `1,024`-token packed windows (`50%` cross-window memory carry with gradients).
   * Optional `--imprint-steps` cold-start phase (`K=1`) on lightweight chat/math/recall traces to break `pass@G = 0`.
2. **Stage 2 — Unified RL + Natural Selection (`main.py evolve-rl`, `K=1 -> K=4`):**
   * Keeps the frozen Stage 1 `K=1` stem cell as the permanent KL anchor (`1x` compute, exact across mitosis).
   * Runs KV-cached batched **Online GRPO** on verifiable reasoning (`arithmetic`, `var_track`, `logic`, `grounded_ctx`,
     `gsm8k`) and **Cross-Window Memory Recall** (backpropagating RL reward directly through `encode_memory` into
     DeltaNet + Key–Value Episodic LSR2), interleaved with **Offline DPO** preference alignment.
   * Simultaneously executes GradMax Tournament Mitosis (`K=1 -> K=4`), RL-ATP Metabolism, and Darwinian Apoptosis.
   * Classic `main.py evolve` (SFT + evolution) and `main.py align-rl` (standalone GRPO + DPO) remain available for
     controlled ablations.

## 6. Mathematical Invariants Verified by Automated Tests

Verified on both unit fixtures (`93/93 pytest`) and the full-scale 4.98M `configs/soma_v6_5m.yaml` model (`d_model=512`, `8×64` columns, `Thalamus=208`, `K=4`):

1. **Strict Causality:** Perturbing any future token `t > i` changes logits at `<= i` by `0.00e+00`.
2. **Document Isolation (`<BOS>`):** In packed batches, attention, conv3, DeltaNet, and Episodic chunks reset cleanly
   at `<BOS>` (`2.07e-5` float32 noise across 4 loops at 4.98M `512d` scale).
3. **Exact KV-Cache Equivalence:** Incremental `SOMACache` decoding matches full recomputed forward passes (`< 1e-4` on
   unit fixtures, `1.10e-4` at full 4.98M `512d` `K=4` scale) for both `K=1` and `K=4`, with and without `mem_state`,
   spanning multiple 16-token episodic chunk boundaries.
4. **Mitosis Newborn Invariance:** Budding a daughter from Mother preserves logits to `5.71e-6` at full 4.98M scale
   (even with `NUM_GENES=5`, `4D` columnar niche, and `mutation_std=0.02`); cloning a daughter splits its vote exactly.
5. **Hybrid LSE + Epanechnikov LSR2 Exact Gradient & Zero Dead Parameters:** Custom `HybridDAMFFN` energy gradient
   matches `torch.autograd.grad` to `1.07e-6`, and all `4,969,041` parameters at `K=4` receive live gradients (`0` silent
   parameters, `28` 3D cortical column matrices orthogonalized independently by Muon).
