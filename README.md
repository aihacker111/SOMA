# SOMA v6

**Self-Organizing Modular Architecture** — a living columnar associative language model under **5,000,000 trainable parameters** (`4.62M` at `K=1` → `4.97M` at `K=4`) that unifies $O(d)$ linear working memory, $O(e^{512})$ 4-layer forgetting & episodic memory, parallel SwiGLU + compositional Dense Associative Memory, and Darwinian RL evolution over a native **1,024-token** window with **exact per-loop KV-caching**.

![SOMA v6 Architecture](docs/figures/soma_v6_architecture.png)

> Vector version for LaTeX papers: [`docs/figures/soma_v6_architecture.svg`](docs/figures/soma_v6_architecture.svg).  
> Philosophy & biological motivation (Vietnamese): [IDEA.md](IDEA.md) · Exact equations & invariants: [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Core Design

1. **Thalamus + 8 Monarch Cortical Columns (`d_model = 512`, `head_dim = 64`, ≤ 5M):**
   * Weight-tied **Thalamus Adapter** (`3,072 ↔ 256 ↔ 512`) feeds **8 anatomical cortical columns × 64 neurons** wired with **0-param 50/50 Monarch association-fiber column mixing** (`P = P^T`, diagonal-dominant fixed-point stability + all-to-all cross-column coupling) + global white-matter tracts: $y = \mathrm{BlockDiag}_8(P(x); W_{\mathrm{col}}) + U(V^\top x)$.
   * Cuts static projection parameters **4×** while preserving **full-rank `512d` cross-column mixing** across all 8 timescales and memory heads, unlocking **4× larger live fast weights (`32,768`)**, `head_dim = 64`, and **3D Column Muon** (Moonlight RMS `0.2` + `√2` column-width alignment).
2. **Unified 3-Tier Associative Cortex + Exact Per-Loop KV-Cache:**
   * **Tier-1 ($O(d)$ linear, $O(T)$ train / $O(1)$ decode):** Multi-scale 3-tap `Conv-DeltaNet` in Sensory Memory (`32,768` live fast weights, half-lives `8..1024`, exact cross-window carry).
   * **Tier-2 ($O(e^{512})$ non-parametric):** **4-Layer Forgetting Attention (FoX, ICLR 2025, `8Q / 2KV × 64d`)** inside the recurrent cortex (`16` effective layers at `4` loops, `8 MB` KV-cache at `1,024` tokens, fused SDPA kernel) + **256-slot 512d Key–Value Epanechnikov LSR2** episodic bank (`16`-token chunks, `+0` params, expandable to `1,024+` slots at inference).
   * **Tier-3 (compositional generalization):** **Parallel Monarch `ColSwiGLU` (`2,048`) + 8-Column Gated Hybrid LSE+LSR2 DAM** (`1,024` prototypes, $128^8$ combinatorial states, soft-start gate) at `L2` + lightweight `MotorBlock` (`Monarch ColSwiGLU 1,024`).
3. **Functional Artificial Life:**
   * **Late-Loop Morphogenetic Branching (`branch_loops = 2`):** Stem cell (`K=1`) runs early loops (`1×` compute); last 2 refinement loops branch into `K=4` cells with bioelectric reaction-diffusion, private FoX lenses (`r=10` across all 4 FoX layers), `8×96 = 768` columnar DenseAM niches, and clone-invariant energy consensus (`-E_k / d`).
   * **5 Epigenetic Genes** `[lens, niche, diff, β_k, ep]` dynamically specialize sharpness (memorization vs. generalization) and episodic recall sensitivity with exact newborn invariance (`5.71e-6`).
   * **Counterfactual RL-ATP & Darwinian Apoptosis:** Cells earn/lose ATP directly from GRPO rollout advantages (`metabolize_rl`); starved daughters die and rebirth from the highest-ATP donor.
4. **2-Stage Living Training + Homeostatic Data Diet:**
   * **Stage 1 (`K=1`):** Reasoning-First Pretrain (`1,024` window, `50%` cross-window memory) + Cold-Start Imprinting (`--imprint-steps`).
   * **Stage 2 (`K=1 → K=4`, `evolve-rl`):** Frozen `K=1` stem KL anchor + 3-pillar balanced training (**40% Multi-turn Chat/Think SFT** with memory carry + **35% CUDA-Graph Online GRPO** on math, word problems, logic, `<CTX>`, and cross-window recall + **25% Length-Normalized DPO-Positive**) + **Homeostatic Balancing** (`count^0.30` stratification, Loss-EMA balancing, and ZPD RL curriculum).

---

## Parameter Budget (`configs/soma_v6_5m.yaml`)

| Component | `K = 1` | `K = 4` |
|---|---:|---:|
| Thalamus Language Adapter (`3,072 × 256 ↔ 512`, tied) | 1,048,832 | 1,048,832 |
| Motor Readout (`8-Col Monarch SwiGLU 1,024 + tract 16`) | 214,016 | 214,016 |
| Sensory Memory (`8×64 Conv-DeltaNet` + `512d KV Ep-LSR2`) | 357,905 | 357,905 |
| 4-Layer 8-Column Monarch All-FoX Cortex (`4L FoX 8Q/2KV` + `4L SwiGLU 2,048` + Parallel `8×128` MH-GDAM) | 2,879,616 | 2,879,616 |
| Cortical Engine + Mother Persona (`512d`) | 118,306 | 118,306 |
| Differentiated Cells (`5` genes, `r=10` 4-layer FoX lenses, `8×96` columnar DAM niche) | 38 | 350,366 |
| **Total Trainable Parameters** (`cap = 5,000,000`, `30,959` free) | **4,618,713** | **4,969,041** |
| Live Non-Parametric State (`32,768` fast weights + `256×512` KV episodes) | `0` params | `0` params |

Verified on full-scale `4.97M` (`K=4`, `d=512`): strict causality `0.00e+00`, mitosis newborn invariance `2.86e-6`, exact `SOMACache` vs full `3.43e-6`, silent parameters `0 / 4,969,041`.

---

## Quick Start

```bash
pip install -r requirements.txt
pytest tests -q                         # architecture, cache, memory, evolution, balancing & CLI suite
python3 main.py inspect --device cpu    # verify exact K=1 / K=4 parameter budget and forward pass
```

## Training & Evaluation

Run the full 2-stage pipeline on one GPU via `bash scripts/train_soma_v6.sh cuda:0`, or step by step:

```bash
# 1. Prepare open-license Reasoning-First data (3K single-digit BPE, 1,024 window, ~30K verifiable RL tasks)
python3 main.py prepare-data --config configs/soma_v6_5m.yaml --data-dir data/soma_v6_3k

# 2. Optional component ablation (e.g. d=512 8-Column vs matched 4.96M d=256 Dense & Transformer)
python3 main.py ablate --config configs/soma_v6_5m.yaml --data-dir data/soma_v6_3k \
  --variants full,dense_256,no_tracts,transformer --steps 2000 --device cuda:0 --amp

# 3. Stage 1: K=1 Embryo pretraining + Cold-Start Imprinting
python3 main.py pretrain --config configs/soma_v6_5m.yaml --data-dir data/soma_v6_3k \
  --run-dir runs/soma_v6/stage1 --device cuda:0 --amp --preload-gpu --compile

# 4. Stage 2 (Unified): Online GRPO + Interleaved DPO + RL-ATP Mitosis/Apoptosis (K=1 -> K=4)
python3 main.py evolve-rl --config configs/soma_v6_5m.yaml --data-dir data/soma_v6_3k \
  --init-from runs/soma_v6/stage1 --run-dir runs/soma_v6/stage2_rl --device cuda:0 --amp

# 5. Benchmark & interactive terminal chat (exact O(1) KV-cache)
python3 main.py benchmark --run-dir runs/soma_v6/stage2_rl --device cuda:0 --amp
python3 main.py chat --run-dir runs/soma_v6/stage2_rl --device cuda:0
```

* Settings live in [`configs/soma_v6_5m.yaml`](configs/soma_v6_5m.yaml); CLI flags override YAML keys.
* Classic `main.py evolve` (SFT + evolution) and `main.py align-rl` (standalone GRPO + DPO) remain supported.

---

## Reasoning-First Data Mix (100% Open Licenses + Homeostatic Balancing)

| Phase | Datasets (Parquet-native, verified live on HF Hub) | Self-Balancing Mechanism |
|---|---|---|
| **Stage 1 Pretrain** | `TinyStoriesV2`, `TinyDialogues`, `SODA`, `Cosmopedia v2`, `FineWeb-Edu`, **`FineMath-4plus`**, **`ScienceQA`** (text), **`MetaMathQA`** (GSM), Synthetic Planning (`8%`) | Linear curriculum token mixer (`start → end`) |
| **Imprinting / Chat** | **`SmolTalk2`** (`everyday_convs_think` + `systemchats_think`), **`Dolphin-R1`** (`reasoning-flash`), **`Smol-SmolTalk`**, **`SODA`** (Theory-of-Mind `<THINK>`), **`ScienceQA`**, **`ECQA`**, **`StrategyQA`**, **`SlimOrca-Dedup`**, `GSM8K`, **`MetaMathQA`**, **`OpenMathInstruct-2`** (GSM), `Orca-Math`, **`SVAMP`** | `HomeostaticDomainBalancer` ($N_d^{0.30}$ prior + live per-sample Loss-EMA) |
| **Stage 2 `evolve-rl`** | 40% Multi-turn Chat/Think SFT (`ChatLoader`, 30% memory carry) + 35% Verifiable GRPO (`GSM8K` + `OpenMathInstruct-2 GSM` + `SVAMP` + `StrategyQA` + Synthetic `word_math`/logic/recall) + 25% DPO-Positive (`SmolTalk2 Preference` + `UltraFeedback`) | `HomeostaticDomainBalancer` + `HomeostaticRLCurriculum` (active ZPD targeting + GRPO/DPO homeostasis) |

---

## Repository

```
main.py                 CLI entry point
configs/                soma_v6_5m.yaml (default), soma_v5_5m.yaml
scripts/                train_soma_v6.sh
docs/figures/           soma_v6_architecture.png (300 DPI) & .svg (vector)
soma/
  cli.py                inspect, prepare-data, pretrain, evolve-rl, evolve, align-rl, benchmark, ablate, chat
  core/
    config.py             SOMAConfig, SOMACache, SOMAOutput
    primitives.py         RMSNorm, CorticalColumnLinear, RoPE, causal_conv3, ForgettingAttention (FoX)
    adapters.py           Thalamus LanguageAdapter (3,072 <-> 256 <-> 512)
    memory.py             GatedDeltaFastWeights (32K fw, WY + O(1) cache), 512d KV EpisodicLSRMemory
    cortex.py             UnifiedAssociativeLayer, 8-Col MHGatedDAMFFN, CorticalColumnSwiGLU, MotorBlock
    graph.py              CorticalEngine (bioelectric reaction-diffusion, clone-invariant energy consensus)
    organism.py           SOMAOrganism (late-loop branching, 4D columnar niche, exact SOMACache)
    morphogenesis.py      orthogonal DNA mitosis (NUM_GENES=5), exact newborn invariance, rebirth
    generation.py         exact KV-cached generate / generate_batch, breadth search, response scoring
    checkpoint.py         soma_v6 save & load
  corpus/               tokenizer, planning tasks (word_math), verified HF sources, prepare, homeostatic loaders
  training/             3D Column HybridMuonAdamW, pretrain (+imprint), evolve_rl, evolution (RL-ATP & apoptosis)
  evaluation/           benchmark, TransformerBaseline, ablation suite (incl. dense_256 & no_tracts)
  interface/            chat session (memory window eviction) & terminal UI
tests/                  full unit, cache, balancing, evolution & end-to-end CLI test suite
```
