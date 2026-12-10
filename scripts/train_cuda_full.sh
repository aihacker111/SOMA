#!/usr/bin/env bash
# 5-Stage Strategic CUDA GPU Training Pipeline for SOMA v0.7
# Architecture: CPU (Looped Cells) + RAM (Engram O(1)) + ROM (Mini-RAG) + Warm Neural Voice
#
# Run on NVIDIA GPU (Google Colab / Kaggle / RunPod / Linux CUDA server),
# then copy `runs/cuda_final_v07/` back to your laptop and run:
#   python main.py chat --run-dir runs/cuda_final_v07 --device cpu --voice

set -euo pipefail
DEVICE="${DEVICE:-cuda:0}"

echo "=== [0/5] Downloading all real open scientific datasets (13,682 records) ==="
python main.py download-data

echo "=== [1/5] STAGE 1 (40%): Language + Engram RAM Foundation (SciQ -> Cell 0 Broca) ==="
python main.py evolve \
  --device "${DEVICE}" --amp --compile \
  --data-mode real \
  --epochs language \
  --steps-per-epoch 800 \
  --batch-size 64 \
  --loops 6 \
  --max-cells 10 \
  --run-dir runs/cuda_s1_lang

echo "=== [2/5] STAGE 2 (20%): Mini-RAG ROM Reading + Symbolic Reasoning (AI Feynman + MiniF2F Lean 4) ==="
python main.py evolve \
  --device "${DEVICE}" --amp \
  --resume runs/cuda_s1_lang \
  --data-mode real \
  --epochs math,proof \
  --steps-per-epoch 400 \
  --batch-size 64 \
  --loops 8 \
  --run-dir runs/cuda_s2_logic

echo "=== [3/5] STAGE 3 (20%): Vision & World Model JEPA + FSQ Bus (Physics + E. coli DNA Biology) ==="
python main.py evolve \
  --device "${DEVICE}" --amp \
  --resume runs/cuda_s2_logic \
  --data-mode real \
  --epochs physics,biology \
  --steps-per-epoch 400 \
  --batch-size 64 \
  --loops 6 \
  --run-dir runs/cuda_s3_world

echo "=== [4/5] STAGE 4 (10%): Executable Coding, ARC-AGI & Self-Reflection (CS + Sleep STaR) ==="
python main.py evolve \
  --device "${DEVICE}" --amp \
  --resume runs/cuda_s3_world \
  --data-mode real \
  --epochs cs \
  --steps-per-epoch 400 \
  --batch-size 64 \
  --loops 8 \
  --run-dir runs/cuda_s4_cs

echo "=== [5/5] STAGE 5 (10%): Dedicated Self-Evolving Neural Voice (Warm Glottal Vocal Tract) ==="
# Optional: drop real human .wav clips into data/speech_wavs/<word>/*.wav before this stage!
python main.py evolve \
  --device "${DEVICE}" --amp \
  --resume runs/cuda_s4_cs \
  --data-mode real \
  --epochs voice \
  --steps-per-epoch 300 \
  --batch-size 32 \
  --loops 4 \
  --run-dir runs/cuda_final_v07

echo "=== Analysis ==="
python main.py analyze --run-dir runs/cuda_final_v07
echo ""
echo "DONE! Copy runs/cuda_final_v07/ to your laptop and chat with:"
echo "  python main.py chat --run-dir runs/cuda_final_v07 --device cpu --voice"
