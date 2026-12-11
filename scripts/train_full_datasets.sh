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

# Customize corpus cap per source (MB): 1200 MB/source across 4 sources -> ~1.4-2.0 BILLION clean tokens!
CORPUS_MB="${CORPUS_MB:-${FINEWEB_MB:-1200}}"
DEVICE="${DEVICE:-cuda:0}"

echo "=== SOMA v0.9 Training on device: ${DEVICE} | CORPUS_MB=${CORPUS_MB} ==="

echo "=== [Phase 0A] Downloading real Human Chat SFT & scientific datasets (OASST2, Empathetic, SmolTalk, Dolly, SciQ, Feynman, MiniF2F, ARC, MBPP, DNA) ==="
python main.py download-data

echo "=== [Phase 0B] Streaming large-scale pretraining corpora (TinyStories + Simple Wiki + FineWeb-Edu + Cosmopedia-v2) ==="
# Skip re-packing if train.bin already exists (set FORCE_CORPUS=1 to rebuild with larger corpus!)
if [[ "${FORCE_CORPUS:-0}" == "1" || ! -f "data/corpus/train.bin" ]]; then
  python main.py prepare-corpus \
    --sources tinystories,simple_wiki,fineweb_edu,cosmopedia \
    --max-mb "${CORPUS_MB}" \
    --vocab-size 2048 \
    --corpus-dir data/corpus
else
  echo "  [Skip] Found existing data/corpus/train.bin — reusing packed BPE corpus (set FORCE_CORPUS=1 to rebuild)."
fi

echo "=== [Phase 1] Large-Scale Language Pretraining (~1.31B tokens, H200-optimized batch=256, CUDA AMP + compile) ==="
# 20,000 steps x 256 batch x 1 grad-accum x 256 seq_len = ~1,310,720,000 tokens (fast on H200!)
python main.py pretrain-lang \
  --corpus-dir data/corpus \
  --device "${DEVICE}" --amp --compile \
  --steps 20000 \
  --batch-size 256 \
  --grad-accum 1 \
  --seq-len 256 \
  --loops 6 \
  --max-cells 10 \
  --lr 3.0e-3 \
  --warmup-steps 500 \
  --eval-every 500 \
  --save-every 2500 \
  --run-dir runs/full_s1_pretrain

echo "=== [Phase 2] Human-Like Conversational & Scientific SFT + Emergent Language + Mini-RAG ROM ==="
python main.py evolve \
  --device "${DEVICE}" --amp \
  --resume runs/full_s1_pretrain \
  --data-mode real \
  --epochs language \
  --steps-per-epoch 4000 \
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
