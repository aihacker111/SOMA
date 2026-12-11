#!/usr/bin/env bash
# SOMA v0.9 — Feynman-Style Math, Code & Eloquent Explainer Pipeline (50-Loop Deep Recurrence)
#
# Focuses 100% of the <= 5M 10-cell organism on:
#   1. Eloquent, warm, easy-to-understand English writing & pedagogy (Cosmopedia-v2 + FineWeb-Edu + OASST2 + Empathetic)
#   2. Step-by-step Mathematics & Formal Proofs (FineMath + GSM8K + AI-Feynman + MiniF2F Lean 4)
#   3. Clean Python Programming & Algorithms (Python Code + Code-Alpaca + MBPP + ARC-AGI)
#   4. Open-Ended Emergent Cellular Script + 50-Loop Reasoning + Official Qwen/DeepSeek/Codex Benchmarks
#
# Usage:
#   DEVICE=cuda:0 bash scripts/train_math_code_mentor.sh

set -euo pipefail

DEVICE="${DEVICE:-cuda:0}"
CORPUS_MB="${CORPUS_MB:-1200}"
LOOPS="${LOOPS:-50}"
BPTT_LOOPS="${BPTT_LOOPS:-10}"
PRETRAIN_LOOPS="${PRETRAIN_LOOPS:-${LOOPS}}"

echo "=== SOMA v0.9 Math + Code + Eloquent Mentor | DEVICE=${DEVICE} | CORPUS_MB=${CORPUS_MB} | LOOPS=${LOOPS} ==="

echo "=== [Step 1] Download real Math, Code, Proof & Eloquent Human SFT datasets ==="
python main.py download-data

echo "=== [Step 2] Pack focused ~2.0-2.5B token corpus (Cosmopedia + FineWeb-Edu + FineMath + Python Code + TinyStories) ==="
if [[ "${FORCE_CORPUS:-0}" == "1" || ! -f "data/corpus/train.bin" ]]; then
  python main.py prepare-corpus \
    --sources cosmopedia,fineweb_edu,finemath,python_code,tinystories \
    --max-mb "${CORPUS_MB}" \
    --vocab-size 2048 \
    --corpus-dir data/corpus
else
  echo "  [Skip] Reusing existing data/corpus/train.bin (set FORCE_CORPUS=1 to rebuild)."
fi

echo "=== [Step 3] Phase 1 Pretraining (~1.97B tokens, ${PRETRAIN_LOOPS} loops, CUDA AMP + compile) ==="
python main.py pretrain-lang \
  --corpus-dir data/corpus \
  --device "${DEVICE}" --amp --compile \
  --steps 15000 \
  --batch-size 256 \
  --grad-accum 1 \
  --seq-len 256 \
  --loops "${PRETRAIN_LOOPS}" \
  --bptt-loops "${BPTT_LOOPS}" \
  --max-cells 10 \
  --lr 2.5e-3 \
  --warmup-steps 600 \
  --eval-every 500 \
  --save-every 2500 \
  --run-dir runs/mentor_s1_pretrain

echo "=== [Step 4] Phase 2 Eloquent Writing + Human Dialogue + Explained Math/Code SFT (${LOOPS} loops) ==="
python main.py evolve \
  --device "${DEVICE}" --amp \
  --resume runs/mentor_s1_pretrain \
  --data-mode real \
  --epochs language \
  --steps-per-epoch 4000 \
  --batch-size 32 \
  --loops "${LOOPS}" \
  --bptt-loops "${BPTT_LOOPS}" \
  --run-dir runs/mentor_s2_eloquent

echo "=== [Step 5] Phase 3 Cellular Evolution: Math (GSM8K+Feynman), Formal Lean 4 Proofs & Python/ARC CS (${LOOPS} loops, up to 10 cells) ==="
python main.py evolve \
  --device "${DEVICE}" --amp \
  --resume runs/mentor_s2_eloquent \
  --data-mode real \
  --epochs math,proof,cs \
  --steps-per-epoch 1500 \
  --batch-size 32 \
  --loops "${LOOPS}" \
  --bptt-loops "${BPTT_LOOPS}" \
  --max-cells 10 \
  --target-cells 10 \
  --run-dir runs/mentor_final_v09

echo "=== [Step 6] Official Qwen/DeepSeek/Codex Benchmark Suite + Test-Time Loop Scaling Sweep ==="
python main.py benchmark \
  --run-dir runs/mentor_final_v09 \
  --device "${DEVICE}" --amp \
  --tasks arc_easy,sciq,piqa,mmlu_math,mmlu_cs,gsm8k,humaneval,mbpp,minif2f \
  --loop-sweep "6,16,32,${LOOPS}" \
  --limit 200

echo "=== [Done] Launch animated chat with: python main.py chat --run-dir runs/mentor_final_v09 --device ${DEVICE} --loops ${LOOPS} ==="
