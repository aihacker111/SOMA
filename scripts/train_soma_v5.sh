#!/usr/bin/env bash
# Full SOMA v5 pipeline on one CUDA GPU.
#   bash scripts/train_soma_v5.sh [device] [config] [data_dir] [run_root]
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DEVICE="${1:-cuda:0}"
CONFIG="${2:-configs/soma_v5_5m.yaml}"
DATA="${3:-data/soma_v5_3k}"
RUNS="${4:-runs/soma_v5}"
ON=(--config "$CONFIG" --device "$DEVICE" --amp)

python3 main.py inspect "${ON[@]}"
[ -f "$DATA/manifest.json" ] || python3 main.py prepare-data --config "$CONFIG" --data-dir "$DATA"
python3 main.py pretrain "${ON[@]}" --data-dir "$DATA" --run-dir "$RUNS/stage1" --preload-gpu --compile
python3 main.py evolve "${ON[@]}" --data-dir "$DATA" --init-from "$RUNS/stage1" --run-dir "$RUNS/stage2"
python3 main.py align-rl "${ON[@]}" --data-dir "$DATA" --init-from "$RUNS/stage2" --run-dir "$RUNS/stage3"
python3 main.py benchmark --run-dir "$RUNS/stage3" --device "$DEVICE" --amp

echo "Chat: python3 main.py chat --run-dir $RUNS/stage3 --device $DEVICE"
