# SOMA v4 — Cortical Morphogenesis Language Model

> **Can a `<= 5M` parameter multicellular Neural Cellular Automata + Equilibrium Looped Transformer grow from 1 embryonic cell into 8 differentiated cortical cells and reason beyond static LLMs?**

SOMA v4 is a clean, mathematically verified, purely language-first architecture (~4.9K lines, down from 24K+ in legacy v3) unifying:

- **Single-Digit 8K BPE Tokenizer** (`0..9` never merged into multi-digit tokens) + non-truncating multi-turn **ChatML** (`<USER>...<END><ASST>...<END>`).
- **Cortical Morphogenesis (`1 -> 8` Differentiated Cells, `4.86M <= 5M` params):** 1L Prelude + 2L Canonical Mother DNA (Causal NCA + GQA FlashAttention + SwiGLU) + 7 Differentiated Daughters (Epigenetic Q/V Attention Lenses + Private Cytoplasmic SwiGLU Niches) connected via a symmetric **Small-World Ring Graph** ($\text{deg}=4$, diameter $=2$) with Reaction-Diffusion + Decentralized Per-Token Alive Consensus.
- **3-Loop Baldwin Training:**
  1. **Loop 1 (`pretrain`)**: Embryonic Stem Cell `C_0` on `HuggingFaceTB/smollm-corpus` (`Muon + WSD`, 3 losses).
  2. **Loop 2 (`evolve`)**: `1 -> 8` Tournament Mitosis + Exact Probability-Splitting Birth + NCA Self-Healing Replay Pool + Backprop-Free Outer-Loop Antithetic NES (~288-float Cortical Genome) + ATP Apoptosis/Rebirth on `HuggingFaceTB/smol-smoltalk` (4 losses, 0% truncation).
  3. **Loop 3 (`align-rl`)**: Verifiable Reasoning GRPO (GSM8K + programmatic VarTrack/Arithmetic/Logic/Grounded `<CTX>`, exact Step-0 `kl == 0.0`) + RPO-Stabilized DPO (`HuggingFaceH4/ultrafeedback_binarized`).
- **4-Part Scientific Proof Suite (`benchmark`)**: Test-Time Depth Scaling ($4 \to 24+$ loops), OOD Reasoning Depth Extrapolation, Biological Self-Healing under Cell Lesion, and Emergent Cortical Specialization Heatmap.

See [ARCHITECTURE.md](ARCHITECTURE.md) for full equations and parameter math.

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Inspect Parameter Budget & Verify Math Tests
```bash
python3 main.py inspect --config configs/micro_5m.yaml --device cpu
pytest tests/test_soma_v4.py -v
```

### 3. Full H200 / CUDA Training Pipeline (Micro `<= 5M`)

Or run all stages automatically via `bash scripts/train_soma_v4_h200.sh cuda:0 configs/micro_5m.yaml`, or step by step:

```bash
# Step 1: Prepare clean non-truncated 3-dataset pipeline (SmolLM-Corpus + SmolTalk + UltraFeedback + GSM8K)
python3 main.py prepare-data \
  --data-dir data/soma_v4_8k \
  --vocab-size 8192 \
  --max-seq-len 512 \
  --pretrain-tokens 500000000 \
  --max-sft-convs 120000 \
  --max-dpo-pairs 20000

# Step 2: Loop 1 — Embryonic Stem Cell Pretraining (K=1, GPU VRAM preloaded + block torch.compile)
python3 main.py pretrain \
  --config configs/micro_5m.yaml \
  --data-dir data/soma_v4_8k \
  --run-dir runs/soma_v4_micro5m/stage1_pretrain \
  --device cuda:0 --amp --preload-gpu --compile \
  --steps 12000 --batch-size 64 --grad-accum 2

# Step 3: Loop 2 — Cortical Morphogenesis (1 -> 8 Differentiated Cells + Outer-Loop Antithetic ES, ~5 GB VRAM!)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 main.py evolve \
  --config configs/micro_5m.yaml \
  --data-dir data/soma_v4_8k \
  --init-from runs/soma_v4_micro5m/stage1_pretrain \
  --run-dir runs/soma_v4_micro5m/stage2_evolve \
  --device cuda:0 --amp \
  --steps 8000 --batch-size 16 --grad-accum 2 --target-cells 8 \
  --tournament-candidates 4 --es-every 400 --es-pop 6

# Step 4: Loop 3 — Verifiable GRPO + RPO-Stabilized DPO Alignment
python3 main.py align-rl \
  --config configs/micro_5m.yaml \
  --data-dir data/soma_v4_8k \
  --init-from runs/soma_v4_micro5m/stage2_evolve \
  --run-dir runs/soma_v4_micro5m/stage3_aligned \
  --device cuda:0 --amp \
  --grpo-steps 150 --grpo-group 4 --dpo-steps 400 --dpo-batch-size 16

# Step 5: Scientific Proof Suite & Interactive Multi-Turn Chat
python3 main.py benchmark --run-dir runs/soma_v4_micro5m/stage3_aligned --device cuda:0 --amp --num-tasks 40 --loops 4,8,12,24
python3 main.py chat --run-dir runs/soma_v4_micro5m/stage3_aligned --device cuda:0 --loops 12 --breadth 4
```

To scale up to the optional ~25M model using the exact same code & dataset, swap `--config configs/micro_5m.yaml` for `--config configs/sweetspot_27m.yaml`.

---

## Repository Map

- `soma/tokenizer.py` — Single-Digit 8K BPE + Non-Truncating Multi-Turn ChatML
- `soma/model.py` — Unified 2D Cortical Sheet (`SOMAOrganism`), 3-Channel Graph, Ouro + EqR Breadth, Probability-Splitting Mitosis
- `soma/dynamics.py` — `CorticalReplayPool` + `CorticalEvolutionEngine` (Tournament Mitosis, Antithetic NES, ATP Apoptosis/Rebirth)
- `soma/data.py` — Clean 3-Dataset Pipeline + Exact Programmatic Verifiable Reasoning Generator & Verifier
- `soma/train.py` — 3-Loop Baldwin Trainer (`run_pretrain`, `run_evolution`, `run_align_rl`)
- `soma/muon.py` — Batched Hybrid Muon + Fused AdamW with Zero-Amnesia Mitotic Momentum Inheritance
- `soma/benchmark.py` — 4-Part Scientific Proof Suite + Iso-Param Dense Transformer Baseline
- `soma/chat.py` — Multi-Turn ChatML Terminal UI (`/talk <0..7|all>`, `/loops`, `/breadth`, `/ctx`, `/stats`)
- `main.py` — Unified 7-command CLI (`inspect`, `prepare-data`, `pretrain`, `evolve`, `align-rl`, `benchmark`, `chat`)
- `tests/test_soma_v4.py` — Full mathematical & end-to-end verification suite
