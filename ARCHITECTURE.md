# SOMA v4 — Cortical Morphogenesis Language Model (`<= 5M` Micro Default)

SOMA v4 replaces monolithic static Transformers with a **single unified biological principle**:
a language model grows from **1 Embryonic Stem Cell (`C_0`)** into an **8-cell Differentiated Cortical Sheet (`C_0 .. C_7`)** that thinks via **Neural Cellular Automata (NCA) + Equilibrium Looped Transformers (EqR / Ouro)** under a **3-Loop Baldwin Training** regime (Predictive Embryo → Morphogenesis + Outer-Loop Evolution → Verifiable RL).

---

## 1. Core Unified Equation (2D Cortical Sheet `K cells × T tokens`)

Given input token sequence $x \in \{0, \dots, V-1\}^T$ (Single-Digit 8K BPE):

1. **Sensory Prelude (1L Causal Transformer):**
   $$x_{\text{pre}} = \text{Prelude}(\text{EmbProj}(\text{TokEmb}(x))) \in \mathbb{R}^{T \times D}$$
2. **Initialize Dual-State Cortical Sheet (TRM Latent + Hypothesis Streams):**
   $$z_k^{(0)} = x_{\text{pre}} + \text{persona}_k + \epsilon_k, \qquad y_k^{(0)} = x_{\text{pre}} \qquad (k = 0 \dots K-1)$$
3. **Recurrent Equilibrium Loop ($s = 1 \dots L_{\text{test}}$, trained on $L \in [4, 16]$, extrapolated to $24\text{--}64+$):**
   - **Input Re-Injection (Fixed-Point Anchoring):**
     $$\tilde{z}_k = z_k^{(s-1)} + \sigma(g_{\text{anc}}) \odot \text{Norm}(W_{\text{in}} x_{\text{pre}})$$
   - **Channel 2 — Horizontal Inter-Cell Cortical Reaction-Diffusion (Small-World Ring Graph $\mathcal{G}_K$, $\text{deg} \le 4$, diameter $\le 2$):**
     $$u_k = W_m \tilde{z}_k + m_k^{\text{DNA}}, \qquad \alpha_{k \to j}(i) = \text{softmax}_{j \in \mathcal{N}(k)}\!\left(\frac{\langle W_q u_k[i], W_k u_j[i]\rangle}{\sqrt{d_m}}\right)$$
     $$\Delta_{\text{diff}}(k, i) = \sum_{j \in \mathcal{N}(k)} \alpha_{k \to j}(i)\,(\tilde{z}_j[i] - \tilde{z}_k[i]), \qquad \hat{z}_k = \tilde{z}_k + g_{\text{diff}}(k)\,\text{PercProj}\!\left([\text{Norm}(\tilde{z}_k); \text{Norm}(\Delta_{\text{diff}})]\right)$$
     where $\text{PercProj}$ is **zero-initialized** for exact zero-disruption birth.
   - **Channel 1 — Intra-Cell Strictly-Causal Cortical Microcircuit (2-Layer Canonical Mother DNA + Per-Daughter Epigenetic Q/V Lenses & Private SwiGLU Niche):**
     - Local causal NCA depthwise Conv ($k=3$) + causal neighbor gradient $\hat{z}_i - \hat{z}_{i-1}$
     - 2-layer Sandwich-RMSNorm Causal GQA FlashAttention + batched `torch.bmm` per-daughter Epigenetic Q/V Attention Lenses (rank $r=16$) + Private Cytoplasmic SwiGLU Niche ($288$). Two full causal attention layers per loop guarantee Anthropic's **2-Layer Induction Head** theorem for exact copying, arithmetic carry, and grounded `<CTX>` lookup.
   - **Symmetric Async Firing ($p=0.85$) & Symmetric Self-Healing Knockout ($p=0.20$ across ANY daughter $1 \dots K-1$ — zero odd-cell bias!):**
     $$z_k^{(s)} = z_k^{(s-1)} + u_{k,i}\,(z_k^{\text{new}} - z_k^{(s-1)}), \qquad y_k^{(s)} = \text{Norm}\!\left(y_k^{(s-1)} + \sigma(g_y)\odot W_y z_k^{(s)}\right)$$
4. **Channel 3 — Decentralized Per-Token Alive Consensus + Motor Coda + Ouro Adaptive Exit:**
   $$w_k(i) = \text{softmax}_k\!\left(\text{AliveHead}([y_k^{(s)}[i]; m_k^{\text{live}}[i]]) + b_k^{\text{alive}}\right), \qquad y_{\text{out}}[i] = \sum_{k=0}^{K-1} w_k(i)\,y_k^{(s)}[i]$$
   $$\text{logits} = \text{TokEmb}^\top \text{EmbProj}^\top \text{Norm}(\text{Coda}(x_{\text{pre}} + g_{\text{out}}\odot (y_{\text{out}} - x_{\text{pre}})))$$

---

## 2. Exact Parameter Budget (`configs/micro_5m.yaml` — Strictly `<= 5,000,000`)

| Component | Params (`K=1`) | Params (`K=8`) |
|---|---:|---:|
| Factorized Tied Single-Digit 8K BPE (`8192×96 -> 256`) | `811,264` | `811,264` |
| Sensory Prelude (1L) + Motor Coda (1L) | `919,552` | `919,552` |
| Canonical Mother DNA (2L NCA + GQA + SwiGLU + Dual-State + Ouro) | `1,252,097` | `1,252,097` |
| Shared Cortical Reaction-Diffusion Engine | `142,113` | `142,113` |
| Differentiated Cells (`C_0` + 7 Daughters: Lenses + Private Niche + DNA) | `36` | `1,736,736` |
| **Total Trainable Parameters** | **`3,125,062`** | **`4,861,762 <= 5,000,000`** |

Optional scaled sweet-spot (`configs/sweetspot_27m.yaml`): `13,211,206` (`K=1`) → `24,970,562` (`K=8`).

---

## 3. Mathematical Guarantees (Verified in `tests/test_soma_v4.py`)

1. **Zero Future Leakage (`diff < 1e-5`):** Strict causal padding, causal SDPA, token-local diffusion, and fixed-point local idling preserve bit-exact causality across all $K$ cells and $L$ loops.
2. **Exact Zero-Disruption & Probability-Splitting Mitosis (`diff < 1e-4`):**
   - $K=1 \to 2$: newborn starts with zeroed projection matrices + zeroed `perc_proj` $\implies \Delta\text{logits} \equiv 0$.
   - $K \ge 2 \to K+1$: splitting parent's `alive_bias` by $-\ln 2$ satisfies $e^{b_p - \ln 2} + e^{b_p - \ln 2} = e^{b_p}$, preserving exact softmax shares of all siblings, paired with **Zero-Amnesia Optimizer Momentum Inheritance**.
3. **Symmetric Differentiation Loss (Zero Dead-Cell Collapse):**
   $$\mathcal{L}_{\text{diff}} = 0.60\,\underbrace{\max\!\left(0, -\frac{1}{K}\sum_k \log(K\bar{w}_k)\right)}_{\text{Homeostatic Log-Barrier}} + 0.25\,\underbrace{\max\!\left(0, 0.55\ln K - I(X; C)\right)}_{\text{Context-Cell Mutual Information}} + 0.15\,\underbrace{\text{NotchDelta}}_{\text{Sibling Orthogonality}}$$
4. **Backprop-Free Outer-Loop Evolution (Antithetic NES):** Operates strictly on the low-dimensional Cortical Regulatory Genome (`[morphogen_dna, epigenetic_genes, alive_bias]`, ~288 floats at $K=8$) with atomic monotonic validation rollback — completely immune to BPTT vanishing gradients.
5. **Exact Step-0 GRPO Alignment (`KL == 0.0`):** Alignment zeroes all stochastic masks (`eq_noise=0, fire=1, ko=0, early_exit=0`) so policy `train()` matches frozen reference `eval()` bit-for-bit at step 0, guarded by Schulman k3 KL + safety threshold.
6. **Clean Non-Truncating 3-Dataset Pipeline:**
   - Stage 1: `HuggingFaceTB/smollm-corpus` (`fineweb-edu-dedup` 75% + `cosmopedia-v2` 25%) packed `<BOS> doc <EOS>` into `uint16` memmap (`--preload-gpu`).
   - Stage 2: `HuggingFaceTB/smol-smoltalk` strictly filtered `<= 512` BPE tokens (**0% mid-sentence truncation**, assistant-only loss mask).
   - Stage 3: `openai/gsm8k` + exact programmatic Variable Tracking / Arithmetic / Logic / Grounded `<CTX>` tasks (Verifiable GRPO) + `HuggingFaceH4/ultrafeedback_binarized` (RPO-Stabilized DPO).
