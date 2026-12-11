#!/usr/bin/env bash
# SOMA v1.0 — Optimal <= 5M Artificial Life Pipeline (GQA + Prelude-Coda + 5 Specialist Cells + Darwinian GRPO)
#
# Architecture (strictly <= 5.0M params, 0 teacher distillation):
#   - d_model=192, GQA (6Q/2KV), 1L Sensory Prelude + 2L LoopedCell x 16..24 loops + 1L Motor Coda
#   - 1 cell (~1.99M) -> self-evolves via Mitosis Tournaments to 5 specialist cells (~4.98M <= 5M!)
#   - 0-Param Stigmergic Organs: Mini-RAG ROM + Sandbox <CALC> + Darwinian GRPO Sandbox RL
#
# Usage:
#   DEVICE=cuda:0 bash scripts/train_math_code_mentor.sh

set -euo pipefail

DEVICE="${DEVICE:-cuda:0}"
CORPUS_MB="${CORPUS_MB:-1200}"
LOOPS="${LOOPS:-24}"
BPTT_LOOPS="${BPTT_LOOPS:-8}"
GRPO_STEPS="${GRPO_STEPS:-120}"
GRPO_GROUP="${GRPO_GROUP:-6}"

echo "=== SOMA v1.0 Artificial Life (<=5M Core) | DEVICE=${DEVICE} | LOOPS=${LOOPS} (Depth=$((2 + 2*LOOPS))L) | GRPO=${GRPO_STEPS} ==="

echo "=== [Step 1] Download real Math, Code, Proof & Clean Human SFT datasets ==="
python main.py download-data

echo "=== [Step 2] Reuse or pack ~2.3B token corpus (vocab=2048) ==="
if [[ "${FORCE_CORPUS:-0}" == "1" || ! -f "data/corpus/train.bin" ]]; then
  python main.py prepare-corpus \
    --sources cosmopedia,fineweb_edu,finemath,python_code,tinystories \
    --max-mb "${CORPUS_MB}" \
    --vocab-size 2048 \
    --corpus-dir data/corpus
else
  echo "  [Skip] Reusing existing data/corpus/train.bin (set FORCE_CORPUS=1 to rebuild)."
fi

echo "=== [Step 3] Phase 1 Pretraining (~2.3B tokens, d=192 GQA Prelude-Coda, ${LOOPS} loops) ==="
python main.py pretrain-lang \
  --corpus-dir data/corpus \
  --device "${DEVICE}" --amp --compile \
  --steps 12000 \
  --batch-size 256 \
  --grad-accum 2 \
  --seq-len 384 \
  --loops "${LOOPS}" \
  --bptt-loops "${BPTT_LOOPS}" \
  --max-cells 5 \
  --lr 2.5e-3 \
  --warmup-steps 500 \
  --eval-every 500 \
  --save-every 2000 \
  --run-dir runs/alife_v10_pretrain

echo "=== [Step 4] Phase 2 Cellular Evolution (1 -> 5 Specialist Cells <= 5M + Darwinian GRPO Sandbox RL) ==="
python main.py evolve \
  --device "${DEVICE}" --amp \
  --resume runs/alife_v10_pretrain \
  --data-mode real \
  --epochs language,math,proof,physics,cs \
  --steps-per-epoch 2500 \
  --batch-size 32 \
  --loops "${LOOPS}" \
  --bptt-loops "${BPTT_LOOPS}" \
  --max-cells 5 \
  --target-cells 5 \
  --grpo-steps "${GRPO_STEPS}" \
  --grpo-group "${GRPO_GROUP}" \
  --run-dir runs/alife_v10_5cells

echo "=== [Step 5] Official Claude/DeepSeek/Codex Benchmark Suite (Clean Splits + MATH-500) ==="
python main.py benchmark \
  --run-dir runs/alife_v10_5cells \
  --device "${DEVICE}" --amp \
  --tasks arc_easy,sciq,mmlu_math,mmlu_cs,gsm8k,math500,humaneval,mbpp,minif2f \
  --loop-sweep "6,12,${LOOPS}" \
  --best-of 1 \
  --limit 200

echo "=== [Done] Launch adaptive chat: python main.py chat --run-dir runs/alife_v10_5cells --device ${DEVICE} --early-exit 2.0 ==="
