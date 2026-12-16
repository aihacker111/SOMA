# SOMA v5 architecture

## 1. Forward pass

For a window of tokens `x` and the memory `S` of everything before it:

1. **Adapter and prelude.** `h = Prelude(Embed(x))`. The embedding is tied to the output and has the full model
   width, so there is no softmax bottleneck.
2. **Plastic working memory.** `h, S' = Memory(h, S)`
   * *Fast weights* (8,192 values, rewritten at every token):
     `W_t = a_t W_{t-1} + b_t (v_t - a_t W_{t-1} k_t) k_t^T`, `o_t = W_t q_t`.
     A token writes the difference between its value and what memory already predicts for its key. The recurrence is
     evaluated exactly in chunks of 32 with a triangular solve, always in float32.
   * *Slots* (12 registers): a chunk reads what earlier chunks wrote, then a gate decides what to write or keep.
3. **Recurrent cortex.** Each cell `k` holds a latent `z_k` and a hypothesis `y_k`. One loop:
   * re-inject the input: `h = Norm(z_k + g * inject(x_k))`;
   * exchange with neighbours at the same token (reaction-diffusion on the cell graph);
   * two shared layers: causal local filter, attention with private low-rank lenses, the relational branch, and
     SwiGLU with a private niche in the last layer;
   * `z_k <- Norm(h + NLM(last 6 states of z_k))`, where the NLM term belongs to CTM (off by default), and `y_k <- Norm(y_k + g_y W_y z_k)`. `h` already contains
     `z_k`, so this is a plain residual step at full strength (see section 6).
4. **Readout.** With CTM on, pairwise synchronization of neurons over loops modulates `y_k`. The cells vote per token; the coda
   and the tied embedding produce logits. A learned exit gate weights the losses of the last loops.

The **relational branch** matches tokens by content but returns only *where* the match is (its values are functions
of position). It therefore tells roles apart from the names that fill them.

## 2. Parameters (`configs/soma_v5_5m.yaml`)

| Component | K = 1 | K = 4 |
|---|---:|---:|
| Language adapter (3,072 x 256, tied) | 786,688 | 786,688 |
| Prelude and coda | 1,116,288 | 1,116,288 |
| Plastic working memory | 664,080 | 664,080 |
| Mother DNA | 1,748,353 | 1,748,353 |
| Cell-to-cell engine | 142,113 | 142,113 |
| Differentiated cells | 37 | 395,668 |
| **Total** | **4,457,559** | **4,853,190** |

CTM (`use_ctm`) is off by default and would add 80,896 parameters: over two seeds at full size, removing it changed
the loss by +0.003 and -0.005.

`param_cap` is checked when a model is built, at its final number of cells.

## 3. Memory across windows and turns

`SOMAState` always describes the text *before* the current window. This rule keeps every token in exactly one place:

* **Chat.** Recent turns stay in the attention window. When it is full, the oldest turns are written to memory with
  `encode_memory` (adapter, prelude and memory only, no loops) and leave the window.
* **Training does the same thing.** Memory carried between windows is useless unless the model has practised it: in a
  small experiment, recall from the previous window was 95-97% when training carried the state and 3.7% (chance:
  3.1%) when it did not. Stage 1 therefore gives half of its batches the preceding window through memory, with
  gradients. Stage 2 cuts conversations at a turn boundary and adds generated "do you remember?" dialogues.
* **Packed documents are isolated.** In stage 1 a window holds several documents. Attention, local filter, fast
  weights and slots all reset at `<BOS>`.

## 4. Training

1. **Pretrain** (one cell). Muon for matrices, AdamW for the rest. The corpus is packed from child-level stories to
   broader text; the first epoch keeps that order.
2. **Evolve** (one to four cells).
   * *Mitosis*: a tournament of mutated newborns. A child of the mother starts identical to her; a child of a daughter
     shares its parent's vote. Optimizer moments of existing cells are kept.
   * *Genome*: antithetic evolution strategies on 148 regulatory values, committed only when fitness improves.
   * *Apoptosis*: only the weakest daughter, only below 16% of a fair share, and never in the last 20% of training.
   * Selection uses one half of the held-out chats and reporting uses the other.
3. **Align.** GRPO on tasks with exact answers, then DPO. All noise is switched off, so the policy equals its
   reference at step 0.

## 5. Choosing between replies

With `--breadth N`, N latent initializations each write a full reply. Likelihood or convergence alone prefers stock
answers, so the score combines mean log-likelihood, varentropy (instability of the uncertainty), the fixed-point
residual, whether the reply finished, and a penalty for being much shorter than its siblings.

## 6. What has been measured

Tests establish the mechanics: exact fast-weight math, causality, document isolation, unchanged output at birth, the
parameter count, and memory that can be trained. Whether a component improves language is a separate question, and
the answer so far comes from a small study: 1.27M parameters, `d_model` 128, one cell, 700 steps of 12 x 128 tokens
of dialogue, books and news, on a CPU. Validation loss in nats per token, lower is better:

| Model | Seed 0 | Seed 1 |
|---|---:|---:|
| Plain transformer, same size | 3.831 | 3.806 |
| SOMA, v4.5 recurrence (4-10 loops, gradient through 4, step damped twice) | 3.979 | - |
| ... step no longer damped | 3.922 | - |
| ... and no noise | 3.907 | - |
| ... and gradient through every loop | 3.847 | - |
| ... and 4 loops only | 3.832 | 3.827 |
| **SOMA as configured now** (2-6 loops, full gradient, with noise) | **3.857** | **3.840** |
| SOMA as configured now, previous window in memory | 3.834 | 3.819 |

Reading:

* The old recurrence was the weak point. Every layer was scaled by `1 / sqrt(loops)` and so was the update around
  them, so a loop moved the state by about `1 / loops`; and the loops before the last four received no gradient.
* With that repaired, SOMA is close to the transformer but not ahead of it, and a step costs 3-4 times as much.
* The previous window in memory lowers the loss by about 0.02. The transformer row has no such context.
* Before the repair, removing CTM, the relational branch, slots or fast weights changed the loss by at most 0.01,
  which is too small to tell from chance. These ablations have not been repeated since.
* One configuration at one small size. Four cells, long training and reasoning tasks were not part of it.

`main.py ablate` repeats this study at full size on the real data. Run it before a long training run, and drop the
parts that do not pay for themselves.
