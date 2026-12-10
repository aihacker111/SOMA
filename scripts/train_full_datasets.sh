#!/usr/bin/env bash
# Production Full-Dataset CUDA Training Pipeline for SOMA v0.8 (Language-First, Voice Paused)
#
# Phase 0: Download all 6 real scientific datasets + stream FULL TinyStories + FineWeb-Edu + Simple Wiki
# Phase 1: Full-scale Language Pretraining (BPE 2,048 + Packed seq_len=256 + Engram RAM + Looped CPU)
# Phase 2: Full Scientific SFT + Mini-RAG ROM Grounding (SciQ 11,679 samples)
# Phase 3: Full 5-Domain Multimodal Cellular Evolution (AI Feynman, MiniF2F Lean 4, E. coli DNA, ARC-AGI, MBPP)
#
# Requirements on GPU server (Colab / Kaggle / RunPod / NVIDIA):
#   pip install torch --index-url https://download.pytorch.org/whl/cu124
#   pip install -r requirements.txt
# Run:
#   bash scripts/train_full_datasets.sh

set -euo pipefail

# Customize corpus cap per source if disk is limited (0 = FULL TinyStories + FULL Simple Wiki;
# note FineWeb-Edu sample-10BT is huge, so we recommend 500-2000 MB for FineWeb-Edu!)
FINEWEB_MB="${FINEWEB_MB:-500}"
DEVICE="${DEVICE:-cuda:1}"

echo "=== Training on device: ${DEVICE} | FINEWEB_MB=${FINEWEB_MB} ==="

echo "=== [Phase 0A] Downloading real Chat SFT & scientific datasets (Smol-SmolTalk, Dolly-15k, SciQ, AI Feynman, MiniF2F, ARC-AGI, MBPP, DNA) ==="
python main.py download-data

echo "=== [Phase 0B] Streaming full pretraining corpora & training BPE tokenizer (vocab=2,048 -> 10-cell cap <= 5M) ==="
# Skip re-packing if train.bin already exists (set FORCE_CORPUS=1 to rebuild)
if [[ "${FORCE_CORPUS:-0}" == "1" || ! -f "data/corpus/train.bin" ]]; then
  python main.py prepare-corpus \
    --sources tinystories,simple_wiki,fineweb_edu \
    --max-mb "${FINEWEB_MB}" \
    --vocab-size 2048 \
    --corpus-dir data/corpus
else
  echo "  [Skip] Found existing data/corpus/train.bin — reusing packed BPE corpus (set FORCE_CORPUS=1 to rebuild)."
fi

echo "=== [Phase 1] Full-Scale Language Pretraining (Chinchilla Over-trained: ~490M tokens, CUDA AMP + compile) ==="
# 15,000 steps x 64 batch x 2 grad-accum x 256 seq_len = ~491,520,000 tokens (~100x Chinchilla for 5M model!)
python main.py pretrain-lang \
  --corpus-dir data/corpus \
  --device "${DEVICE}" --amp --compile \
  --steps 15000 \
  --batch-size 64 \
  --grad-accum 2 \
  --seq-len 256 \
  --loops 6 \
  --max-cells 10 \
  --lr 2.5e-3 \
  --warmup-steps 400 \
  --eval-every 500 \
  --save-every 2500 \
  --run-dir runs/full_s1_pretrain

echo "=== [Phase 2] Full Conversational & Scientific SFT + Mini-RAG ROM (Smol-SmolTalk + Dolly-15k + SciQ + SOMA Identity) ==="
python main.py evolve \
  --device "${DEVICE}" --amp \
  --resume runs/full_s1_pretrain \
  --data-mode real \
  --epochs language \
  --steps-per-epoch 3000 \
  --batch-size 64 \
  --loops 6 \
  --run-dir runs/full_s2_sft

echo "=== [Phase 3A] Multimodal Evolution: Symbolic Math & Formal Lean 4 Proofs (AI Feynman + MiniF2F) ==="
python main.py evolve \
  --device "${DEVICE}" --amp \
  --resume runs/full_s2_sft \
  --data-mode real \
  --epochs math,proof \
  --steps-per-epoch 800 \
  --batch-size 64 \
  --loops 8 \
  --run-dir runs/full_s3_logic

echo "=== [Phase 3B] Multimodal Evolution: Physics, Genomics Biology & Visual CS (AI Feynman + DNA + ARC-AGI + MBPP) ==="
python main.py evolve \
  --device "${DEVICE}" --amp \
  --resume runs/full_s3_logic \
  --data-mode real \
  --epochs physics,biology,cs \
  --steps-per-epoch 800 \
  --batch-size 64 \
  --loops 8 \
  --run-dir runs/full_final_v08

echo "=== [Done] Analyzing final evolved 10-cell organism ==="
python main.py analyze --run-dir runs/full_final_v08
echo ""
echo "Copy runs/full_final_v08/ back to your laptop and chat interactively with:"
echo "  python main.py chat --run-dir runs/full_final_v08 --device cpu"
