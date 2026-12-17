#!/usr/bin/env bash
# Full SOMA v6 2-stage living pipeline on one CUDA GPU:
#   Stage 1: K=1 Embryo Pretrain + Cold-Start Imprinting
#   Stage 2: Unified RL (Online GRPO + Cross-Window Recall + Interleaved DPO) + Natural Selection (K=1 -> K=4)
#
# Usage:
#   bash scripts/train_soma_v6.sh [device] [config] [data_dir] [run_root]
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DEVICE="${1:-cuda:0}"
CONFIG="${2:-configs/soma_v6_5m.yaml}"
DATA="${3:-data/soma_v6_3k}"
RUNS="${4:-runs/soma_v6}"
ON=(--config "$CONFIG" --device "$DEVICE" --amp)

python3 main.py inspect "${ON[@]}"
[ -f "$DATA/manifest.json" ] || python3 main.py prepare-data --config "$CONFIG" --data-dir "$DATA"
python3 main.py pretrain "${ON[@]}" --data-dir "$DATA" --run-dir "$RUNS/stage1" --preload-gpu --compile
python3 main.py evolve-rl "${ON[@]}" --data-dir "$DATA" --init-from "$RUNS/stage1" --run-dir "$RUNS/stage2_rl"
python3 main.py benchmark --run-dir "$RUNS/stage2_rl" --device "$DEVICE" --amp

echo "Chat: python3 main.py chat --run-dir $RUNS/stage2_rl --device $DEVICE"
