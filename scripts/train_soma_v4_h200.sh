#!/usr/bin/env bash
# SOMA v4 — End-to-End H200 / CUDA 3-Loop Baldwin Training Pipeline (Micro <= 5M default)
# Usage:
#   bash scripts/train_soma_v4_h200.sh [cuda:0] [configs/micro_5m.yaml]
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DEVICE="${1:-cuda:0}"
CONFIG="${2:-configs/micro_5m.yaml}"
DATA_DIR="data/soma_v4_8k"
RUN_ROOT="runs/soma_v4_micro5m"

echo "=== [0/5] Inspecting SOMA v4 Architecture (${CONFIG}) ==="
python3 main.py inspect --config "${CONFIG}" --device "${DEVICE}" --amp

echo "=== [1/5] Preparing Clean Non-Truncated 3-Dataset Pipeline (${DATA_DIR}) ==="
python3 main.py prepare-data \
  --data-dir "${DATA_DIR}" \
  --vocab-size 8192 \
  --max-seq-len 512 \
  --pretrain-tokens 500000000 \
  --max-sft-convs 120000 \
  --max-dpo-pairs 20000

echo "=== [2/5] Loop 1 — Embryonic Stem Cell Pretraining (K=1 -> C_0) ==="
python3 main.py pretrain \
  --config "${CONFIG}" \
  --data-dir "${DATA_DIR}" \
  --run-dir "${RUN_ROOT}/stage1_pretrain" \
  --device "${DEVICE}" \
  --amp \
  --preload-gpu \
  --compile \
  --steps 12000 \
  --batch-size 64 \
  --grad-accum 2

echo "=== [3/5] Loop 2 — Cortical Morphogenesis & Outer-Loop Antithetic ES (K=1 -> 8) ==="
python3 main.py evolve \
  --config "${CONFIG}" \
  --data-dir "${DATA_DIR}" \
  --init-from "${RUN_ROOT}/stage1_pretrain" \
  --run-dir "${RUN_ROOT}/stage2_evolve" \
  --device "${DEVICE}" \
  --amp \
  --steps 8000 \
  --batch-size 16 \
  --grad-accum 2 \
  --target-cells 8 \
  --tournament-candidates 4 \
  --es-every 400 \
  --es-pop 6

echo "=== [4/5] Loop 3 — Verifiable GRPO + RPO-Stabilized DPO Alignment ==="
python3 main.py align-rl \
  --config "${CONFIG}" \
  --data-dir "${DATA_DIR}" \
  --init-from "${RUN_ROOT}/stage2_evolve" \
  --run-dir "${RUN_ROOT}/stage3_aligned" \
  --device "${DEVICE}" \
  --amp \
  --grpo-steps 150 \
  --grpo-group 4 \
  --dpo-steps 400 \
  --dpo-batch-size 16

echo "=== [5/5] Scientific Proof Suite (Depth Scaling + OOD + Self-Healing + Specialization) ==="
python3 main.py benchmark \
  --run-dir "${RUN_ROOT}/stage3_aligned" \
  --device "${DEVICE}" \
  --amp \
  --num-tasks 40 \
  --loops 4,8,12,24

echo "Done! Launch interactive chat with:"
echo "  python3 main.py chat --run-dir ${RUN_ROOT}/stage3_aligned --device ${DEVICE} --loops 12 --breadth 4"
