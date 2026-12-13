# SOMA v2.0 — Self-Organizing Multicellular Architecture

**Tokenizer-Free Living Multicellular Organism (≤ 5,000,000 Hard Cap, ZERO BPE, ZERO Teacher Model)**

[![Params](https://img.shields.io/badge/5--Cell%20Cap-4.70M%20%E2%89%A4%205M-brightgreen)]()
[![Tokenizer](https://img.shields.io/badge/Tokenizer-FREE%20Raw%20UTF--8%20%2B%20H--Net-blue)]()
[![Memory](https://img.shields.io/badge/3--Tier%20Memory-FlashAttn%20%7C%20Gated%20DeltaNet%20%7C%20Spores-purple)]()
[![Optimizer](https://img.shields.io/badge/Optimizer-Hybrid%20Muon%20%2B%20AdamW-orange)]()
[![Devices](https://img.shields.io/badge/Device-CUDA%20(%2BAMP%2Fcompile)%20%7C%20CPU%20%7C%20MPS-teal)]()

> **SOMA v2.0** là một sinh vật AI đa bào tự tiến hóa trong trần cứng **≤ 5,000,000 tham số** (`1 tế bào = 1,727,027` → `5 tế bào = 4,704,567`):
> * **Tokenizer-Free (ZERO BPE):** Đọc trực tiếp **280 byte UTF-8 thô + thẻ sinh học** (`RawByteCodec`) kết hợp **H-Net Dynamic Byte-Chunking** có mask `<PAD>` nghiêm ngặt (nén động ~4 byte/chunk, 0 `<UNK>`, đọc mọi ngôn ngữ/toán/code).
> * **3 Tầng Trí Nhớ Vô Hạn:** Tier-1 Local FlashAttention + Tier-2 **Gated DeltaNet** (trạng thái $O(1)$ liên tục với `decay_gene` đột biến đa thang thời gian) + Tier-3 **Episodic Spore Bank** (0 tham số trainable, mở rộng vô hạn qua `stream` và `/read`).
> * **Colony Global Workspace & PQ Visual Script:** Các tế bào tranh luận song song 2 vòng (Round 1 → Bus chữ tượng hình PQ tự vẽ `8^4 = 4,096` ký tự lõi × độ dài câu vô hạn, mở rộng khi người nghe nhầm → Round 2 Cross-Attention → Quorum theo từng token).
> * **Động cơ Nội sinh Thống nhất:** Gaussian Surprisal + EMA $k$-step Learning Progress (`arXiv:1703.01732`) + Variational Empowerment (Social, Memory, Evolutionary).
> * **Tối ưu & Kiểm định Trung thực:** Hybrid **Muon + AdamW** (chuẩn Moonlight RMS=0.20, giữ nguyên momentum qua phân bào/phẫu thuật), Sandbox subprocess cách ly có timeout + giới hạn tài nguyên OS, checkpoint `weights_only=True` nguyên tử + `--allow-migrate`, tách sạch tập train/test **MBPP** và **MiniF2F**.

---

## 📁 Cấu trúc Dự án

```text
SOMA/
├── main.py                       # CLI: download-data | prepare-corpus | pretrain-lang | inspect | evolve | reason | chat | stream | benchmark | analyze
├── README.md                     # Hướng dẫn cài đặt & sử dụng SOMA v2.0
├── ARCHITECTURE.md               # Kiến trúc chi tiết & phân bổ tham số (1.73M -> 4.70M <= 5M)
├── IDEA.md                       # Triết lý Artificial Life & 3 trục vượt trần token
├── configs/default.yaml          # Cấu hình mặc định SOMA v2.0
├── tests/test_soma_v2.py         # Bộ pytest kiểm chứng tự động toàn bộ thuật toán & an toàn
└── soma/
    ├── core/
    │   ├── byte_codec.py         # RawByteCodec (280 ký hiệu: 256 UTF-8 bytes + 24 thẻ sinh học)
    │   ├── hnet_sensory.py       # HNetByteRouter nhân quả nghiêm ngặt + PAD masking + overflow telemetry
    │   ├── deltanet.py           # Exact chunkwise WY-parallel Gated DeltaNet O(1) memory
    │   ├── cell.py               # LoopedCell (~744K): FlashAttn + DeltaNet[ends] + mHC-2 + Gaussian JEPA + Verifier
    │   ├── emergent_bus.py       # PQ Visual Self-Reading Bus (8^4 = 4,096 ký tự lõi, communication-need mitosis)
    │   ├── empowerment.py        # Variational Empowerment Organ (InfoNCE Social + Memory)
    │   ├── engram.py             # Engram O(1) hashed 2-byte + 3-byte conditional RAM
    │   ├── surgeon.py            # MetaSurgeonPolicy (14-dim LP + Empowerment, controlled rollback)
    │   ├── checkpoint.py         # Safe weights_only=True loader (--allow-migrate) + atomic backup writer
    │   └── organism.py           # EvoOrganism: Colony Global Workspace, exact chunk-cached decoding, stream_infinite_text
    ├── modalities/               # vision.py, vocal_tract.py (0 TTS ngoài), io.py
    ├── memory/                   # spores.py (Tier-3), hippocampus.py, mini_rag.py, translator.py, evolving_lexicon.py
    ├── env/                      # datasets.py (clean MBPP/MiniF2F splits), prover.py, sandbox.py (isolated subprocess), universe.py (dynamic batch pad), pretrain_corpus.py
    ├── training/                 # muon.py (exact Moonlight RMS=0.20 + momentum-preserving sync), pretrain_lang.py, evolution.py
    ├── eval/                     # benchmark.py (MMLU, ARC, SciQ, PIQA, HellaSwag, GSM8K, MATH-500, HumanEval, MBPP, MiniF2F)
    └── interface/                # chat_session.py (/see, /screen, /cam, /read, /voice, /teach, /addfact, /surgery, /sleep)
```

---

## 🛠️ Cài đặt

Yêu cầu **Python 3.10+** và **PyTorch 2.x**:

```bash
pip install -r requirements.txt
```

---

## 🚀 Quy trình Huấn luyện & Sử dụng Chuẩn (SOMA v2.0)

### 1. Kiểm tra ngân sách tham số & kiến trúc
```bash
python main.py inspect --device cpu --data-mode synthetic
```

### 2. Tải dữ liệu thật & đóng gói Byte Corpus (ZERO BPE)
```bash
python main.py download-data --data-dir data
python main.py prepare-corpus --corpus-dir data/corpus_v2 --data-dir data --max-mb 0
```

### 3. Giai đoạn 1 — Pretraining Ngôn ngữ Byte-Level (Muon + H-Net + DeltaNet + MTP)
```bash
python main.py pretrain-lang \
  --corpus-dir data/corpus_v2 \
  --chat-dir data --chat-mix 0.12 \
  --run-dir runs/soma_v2_pretrain \
  --device cuda:0 --amp --compile \
  --steps 12000 --batch-size 128 --grad-accum 2 --seq-len 512 \
  --loops 16 --bptt-loops 8 --max-cells 5 \
  --lr 2.0e-3 --warmup-steps 400
```

### 4. Giai đoạn 2 — Tiến hóa Đa bào (Mitosis + Colony Debate + Controlled Surgery + RLVR GRPO)
```bash
python main.py evolve \
  --resume runs/soma_v2_pretrain \
  --run-dir runs/soma_v2_evolved \
  --device cuda:0 --amp \
  --data-mode real --data-dir data \
  --epochs language,math,proof,physics,biology,cs \
  --steps-per-epoch 1500 --batch-size 48 \
  --loops 16 --bptt-loops 8 --target-cells 5 --max-cells 5 \
  --grpo-steps 100 --grpo-group 4
```
*(Ghi chú: GRPO trên epoch `proof` tự động bỏ qua nếu máy chưa cài Lean 4 native + bật `--native-lean`, tránh reward hacking `simp`.)*

### 5. Đọc văn bản siêu dài với VRAM $O(1)$ (Gated DeltaNet + Episodic Spores)
```bash
python main.py stream --run-dir runs/soma_v2_evolved --file path/to/book.txt --window-bytes 512 --save-spores
```

### 6. Trò chuyện đa giác quan & Học trực tuyến (Backup nguyên tử tự động)
```bash
python main.py chat --run-dir runs/soma_v2_evolved --device cpu
```
Lệnh trong terminal chat: `/see <img.png>`, `/screen`, `/cam`, `/read <long_file.txt>`, `/voice on|off`, `/listen`, `/teach <think> | <ans>`, `/addfact <fact>`, `/loops <N>`, `/fast <tol|off>`, `/lang`, `/status`, `/surgery`, `/sleep`.

### 7. Chấm điểm chuẩn công nghiệp (Clean Splits)
```bash
python main.py benchmark \
  --run-dir runs/soma_v2_evolved \
  --tasks arc_easy,sciq,mmlu_math,mmlu_cs,gsm8k,math500,humaneval,mbpp,minif2f \
  --loop-sweep 8,16,24 --limit 200 --device cuda:0 --amp
```

### 8. Chạy bộ kiểm thử tự động (`pytest`)
```bash
pytest -q tests/test_soma_v2.py
```
