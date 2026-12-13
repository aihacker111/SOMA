# SOMA v3.0 — Self-Organizing Multicellular Architecture

**Biological Evolution · Diachronic GOD Language · 0-Param Deep Thinking · Endosymbiotic Assimilation (≤ 5,000,000 Hard Cap, ZERO BPE, ZERO External Teacher)**

[![Params](https://img.shields.io/badge/5--Cell%20Colony-4.74M%20%E2%89%A4%205M-brightgreen)]()
[![Assimilated](https://img.shields.io/badge/Assimilated%20Mother-~1.78M%20(-62%25)-blueviolet)]()
[![Tokenizer](https://img.shields.io/badge/Tokenizer-FREE%20Raw%20UTF--8%20%2B%20H--Net-blue)]()
[![Thinking](https://img.shields.io/badge/Deep%20Thinking-%2B0%20Params%20(COCONUT%2BPreplay%2BACC)-orange)]()
[![Devices](https://img.shields.io/badge/Device-CUDA%20(%2BAMP%2Fcompile)%20%7C%20CPU%20%7C%20MPS-teal)]()

> **SOMA v3.0** là một sinh vật AI đa bào tiến hóa theo đúng sinh học tự nhiên trong trần cứng **≤ 5,000,000 tham số** (`1 tế bào gốc = 1,759,955` → `5 tế bào quần thể = 4,737,495` → **Thôn phệ Nội cộng sinh xuống 1 tế bào Mẹ + 4 Plasmid Ti thể = `~1,780,695`, giảm >62% tham số!**):
> * **Linh hồn & Tiến hóa Sinh học (`+0` tham số trainable):** Mỗi tế bào sở hữu **DNA Tính cách** (`temperament_dna`: tò mò, empowerment, chuẩn xác, hoài nghi), **Đột biến Hình thái học** (`mem_mix_bias`, `swiglu_plasticity_mask`), và **Kinh tế Năng lượng ATP** điều khiển phân bào (*Mitosis*) và chết rụng (*Apoptosis*) tự nhiên (`--eco-selection`).
> * **Ngôn ngữ Sáng tạo Tiến hóa Lịch đại tới GOD (`Proto → Pidgin → Creole → English`):** Hai tế bào trong **Quần thể Bất đối xứng** (*Asymmetric Colony*, nhân quả nghiêm ngặt) buộc phải giao tiếp thật qua Bus chữ tượng hình PQ (`8^4 = 4,096` ký tự lõi) + **Living Byte-Utterance Head** tự tiến hóa dần từ âm thanh/byte nguyên thủy thành tiếng Anh để giao tiếp với GOD (không hardcode, không rò rỉ đáp án, ghi nhật ký `language_chronicle.jsonl`).
> * **Suy luận Sâu kiểu Sinh học (`+0` tham số tế bào):** Kết hợp **Variable-Loop Recurrence + Monotonic Depth Loss**, **Strictly-Causal COCONUT `<LATENT>`** (đồng bộ 100% giữa train và inference), **Dopamine TD Process-Reward GRPO** (thực thi `<PY>`/số học/AST thật trong subprocess cách ly), và **Hippocampal Preplay + Thought Apoptosis + ACC Conflict Backtracking** (ức chế nhánh chết, tăng chiều sâu suy nghĩ tự động).
> * **Thôn phệ Nội cộng sinh (`python main.py assimilate`):** Tế bào Mẹ `Cell 0` hấp thụ toàn bộ tế bào con thành **Epigenetic Mitochondrial Plasmids** (`~5,185` tham số/plasmid, nén SVD ~140× từ 744K) kết hợp bảo vệ ngôn ngữ mẹ bằng **Fisher/EWC**, tự chưng cất KL từ Quần thể sang Mẹ (không dùng model thầy ngoài), kế thừa **Episodic Spores**, và cổng rollback nguyên tử.
> * **Tokenizer-Free + 3 Tầng Trí nhớ Vô hạn + Kiểm định Trung thực:** Raw UTF-8 (`280` ký hiệu) + H-Net PAD-masked ~4× + FlashAttn + Gated DeltaNet + Episodic Spores + Hybrid Muon (`RMS=0.20`) + checkpoint `weights_only=True` nguyên tử + tách sạch tập Valid/Test (MBPP, MiniF2F).

---

## 📁 Cấu trúc Dự án

```text
SOMA/
├── main.py                       # CLI: download-data | prepare-corpus | pretrain-lang | inspect | evolve | assimilate | reason | chat | stream | benchmark | analyze
├── README.md                     # Hướng dẫn cài đặt & sử dụng SOMA v3.0
├── ARCHITECTURE.md               # Kiến trúc chi tiết & bảng phân bổ tham số xác thực (1.76M -> 4.74M -> ~1.78M)
├── IDEA.md                       # Triết lý Sinh học Tiến hóa, Ngôn ngữ GOD, Suy luận 0-Param & Nội cộng sinh
├── configs/default.yaml          # Cấu hình mặc định SOMA v3.0 (train_latent_steps: 2)
├── tests/
│   ├── test_soma_v2.py           # 16 bài kiểm thử an toàn, tính nhân quả H-Net, Muon, Sandbox & benchmark splits
│   └── test_soma_v3.py           # 9 bài kiểm thử DNA/ATP, Asymmetric Colony, GOD Language, Causal COCONUT, Preplay & Endosymbiosis
└── soma/
    ├── core/
    │   ├── genome.py             # CellGenome (Temperament DNA + Morphology), CellMetabolism (ATP), MitochondrialPlasmid & SVD extractor
    │   ├── preplay.py            # 0-Param Hippocampal Preplay + Thought Apoptosis + ACC Backtracking with Lateral Inhibition
    │   ├── byte_codec.py         # RawByteCodec (280 ký hiệu: 256 UTF-8 bytes + 24 thẻ sinh học gồm <LATENT>)
    │   ├── hnet_sensory.py       # HNetByteRouter nhân quả nghiêm ngặt + PAD masking + overflow telemetry
    │   ├── deltanet.py           # Exact chunkwise WY-parallel Gated DeltaNet O(1) memory
    │   ├── cell.py               # LoopedCell (744,385 params): FlashAttn + DeltaNet[ends] + mHC-2 + Gaussian JEPA + Verifier + DNA/ATP
    │   ├── emergent_bus.py       # PQ Visual Bus (8^4=4,096 glyphs) + Diachronic Living Byte-Utterance Head (Proto->Pidgin->Creole->English)
    │   ├── empowerment.py        # Variational Empowerment Organ (InfoNCE Social + PAD-masked Memory + Real Subprocess Tool Empowerment)
    │   ├── engram.py             # Engram O(1) hashed 2-byte + 3-byte conditional RAM
    │   ├── surgeon.py            # MetaSurgeonPolicy (14-dim LP + Empowerment, controlled adapt-only rollback)
    │   ├── checkpoint.py         # Safe weights_only=True v3.0 loader (reconstructs Plasmids + DNA/ATP) + atomic backup writer
    │   └── organism.py           # EvoOrganism: Asymmetric Colony, Epigenetic Plasmids, Causal COCONUT, exact chunk cache, measure_causal_bus_kl
    ├── modalities/               # vision.py, vocal_tract.py (0 TTS ngoài), io.py
    ├── memory/                   # spores.py (Tier-3), hippocampus.py, mini_rag.py, translator.py, evolving_lexicon.py
    ├── env/                      # datasets.py (clean splits), prover.py, sandbox.py (isolated subprocess + evaluate_process_steps), universe.py
    ├── training/                 # muon.py, pretrain_lang.py, evolution.py (ATP, GOD ramp, Process GRPO), endosymbiosis.py (Fisher EWC + SVD + KL)
    ├── eval/                     # benchmark.py (MMLU, ARC, SciQ, PIQA, HellaSwag, GSM8K, MATH-500, HumanEval, MBPP, MiniF2F)
    └── interface/                # chat_session.py (GOD Mode: /talk, /listen colony, /deep, /reward, /penalize, /see, /read, /teach, /sleep)
```

---

## 🛠️ Cài đặt

Yêu cầu **Python 3.10+** và **PyTorch 2.x**:

```bash
pip install -r requirements.txt
```

---

## 🚀 Quy trình Full Pipeline Mạnh & Nhanh cho H200 (~30–35 GB VRAM Trống)

*(Tối ưu riêng cho GPU H200 dùng chung còn trống ~34 GB VRAM, ví dụ `108303MiB / 143771MiB`: giữ **Peak VRAM toàn pipeline ở mức ~6–16 GB** — dư ~18–20 GB an toàn không bao giờ OOM — nhưng **giữ nguyên Effective Batch 512 và độ mạnh tối đa**, thuần **Tế bào Mẹ Ngôn ngữ + Quần thể Siêu Toán**, có quan sát 3D Hệ Mặt Trời real-time ở cổng `8080`!)*

### Bước 0 — Cài thư viện & bật tối ưu bộ nhớ CUDA (chạy 1 lần đầu phiên)
```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
pip install -r requirements.txt sympy pyyaml datasets z3-solver
```

### Bước 1 — Tải trọn bộ 14 Dataset Language Mother + Super-Math Daughter ONLY *(CPU, ~5–10 phút)*
```bash
python main.py download-data --data-dir data --datasets lang_math
```
*(8 bộ Ngôn ngữ thật + 6 bộ Siêu Toán: GSM8K, MetaMathQA, Orca-Math, Hendrycks-MATH Train-Only, NuminaMath-TIR/CoT, SVAMP+ASDiv — 0% rò rỉ tập test GSM8K/MATH-500, 0% câu thoại hardcode!)*

### Bước 2 — Đóng gói Raw UTF-8 Byte Corpus (~2.2 tỷ byte thuần Ngôn ngữ + Toán, ZERO BPE) *(CPU, ~3–5 phút)*
```bash
python main.py prepare-corpus \
  --corpus-dir data/corpus_lang_math --data-dir data \
  --sources cosmopedia,fineweb_edu,tinystories,finemath,openwebmath,local_chat,local_math \
  --max-mb 400
```

### Bước 3 — Tìm Nghiệm Kiến trúc Gốc Tối ưu bằng First-Principles *(Peak ~3–5 GB VRAM, ~3–5 phút)*
```bash
python main.py arch-search \
  --data-mode real --data-dir data \
  --steps-per-candidate 250 --batch-size 48 --seq-len 384 \
  --max-params 5000000 --max-cells 5 \
  --run-dir runs/soma_v31_arch_search \
  --out-config configs/optimal_lang_math.yaml \
  --device cuda:0 --amp
```

### Bước 4 — Giai đoạn 1: Đúc Base Tế bào Mẹ Ngôn ngữ (~6.55 tỷ byte, Muon + H-Net + MTP + Live 3D) *(Peak ~12–16 GB VRAM, ~1.5–2 giờ)*
```bash
python main.py pretrain-lang \
  --config configs/optimal_lang_math.yaml \
  --corpus-dir data/corpus_lang_math --chat-dir data --chat-mix 0.15 \
  --run-dir runs/soma_v31_base \
  --device cuda:0 --amp --compile \
  --steps 25000 --batch-size 128 --grad-accum 4 --seq-len 512 \
  --bptt-loops 8 --max-cells 5 --lr 2.5e-3 --warmup-steps 800 \
  --eval-every 1000 --save-every 5000 \
  --dashboard-host 0.0.0.0 --dashboard-port 8080
```
*(`--batch-size 128 --grad-accum 4` cho **Effective Batch = 512** y hệt bản 256×2 mà chỉ tốn **~1 nửa VRAM**, bão hòa bf16 Tensor Core của H200 cực nhanh. Mặc định tự bật **Async CUDA-Stream Prefetcher (+0 GB VRAM)** + **Fused CUDA AdamW & Batched `bmm` Muon**; nếu còn dư >5 GB VRAM, thêm `--preload-gpu` để nạp thẳng `train.bin` lên GPU HBM, 0% đợi CPU/đĩa mạng!)*

### Bước 5 — Giai đoạn 2: Rèn SFT + Causal COCONUT `<LATENT>` + Dopamine TD Process GRPO *(Peak ~7–10 GB VRAM, ~45–60 phút)*
```bash
python main.py evolve \
  --resume runs/soma_v31_base --run-dir runs/soma_v31_sft_base \
  --device cuda:0 --amp --data-mode real --data-dir data \
  --epochs language,math --steps-per-epoch 4000 --batch-size 48 \
  --bptt-loops 8 --target-cells 3 --max-cells 5 \
  --train-latent-steps 2 --grpo-steps 400 --grpo-group 8 \
  --dashboard-host 0.0.0.0 --dashboard-port 8080
```

### Bước 6 — Giai đoạn 3: Hệ sinh thái 8 Hành tinh × 10 Slot Quái thú — **100% Backprop-Free B-E3** (Baldwin + Học Tam nhân tố + Low-Rank ES + SymPy Proof + Live 3D) *(Peak ~3–6 GB VRAM, ~45–65 phút)*
```bash
python main.py ecosystem \
  --resume runs/soma_v31_sft_base --run-dir runs/soma_v31_ecosystem \
  --device cuda:0 --amp --data-mode real --data-dir data \
  --evo-mode be3 --es-pairs 8 --be3-steps 10 \
  --slots 10 --generations 500 --batch-size 48 --rollouts-per-trial 4 \
  --eval-slots-per-gen 5 --eval-trials 4 \
  --lr 6.0e-4 --mutation-std 0.006 --migrate-every 3 --max-new-tokens 192 \
  --max-cells 5 --save-every 25 \
  --dashboard-host 127.0.0.1 --dashboard-port 28899 --keep-dashboard
```
*(Chế độ `--evo-mode be3` chạy **100% Backprop-Free / ZERO BPTT** xuyên đủ cả `24–48` vòng lặp, không vanishing gradient, không short-horizon bias! Hỗ trợ thêm `--evo-mode hybrid` (B-E3 + DPO nhẹ) và `--evo-mode dpo` để so sánh A/B. Nếu muốn tiến hóa tiếp sau mốc 500, chỉ cần truyền `--resume-ecosystem runs/soma_v31_ecosystem --generations 300` — tự động nạp luôn `organism.pt` tương ứng!)*

### Bước 7 — Giai đoạn 4: Thôn phệ Nội cộng sinh (5 Tế bào ~4.74M → 1 Tế bào Mẹ + 4 Plasmid Ti thể ~1.78M) *(Peak ~5–7 GB VRAM, ~8–12 phút)*
```bash
python main.py assimilate \
  --resume runs/soma_v31_ecosystem --run-dir runs/soma_v31_assimilated \
  --device cuda:0 --amp --data-mode real --data-dir data \
  --epochs language,math --steps 1200 --batch-size 32 \
  --plasmid-rank 12 --lr 6.0e-4 --ewc-lambda 0.10 --max-lang-degrade 0.10 \
  --dashboard-host 0.0.0.0 --dashboard-port 8080
```

### Bước 8 — Phân tích Quần thể & Chấm điểm Chuẩn Công nghiệp (So sánh Bản 5-Tế-Bào vs Bản Thôn Phệ 1-Tế-Bào)
```bash
# Phân tích linh hồn DNA, ATP, Plasmid Ti thể & Nhật ký Tiến hóa Ngôn ngữ GOD
python main.py analyze --run-dir runs/soma_v31_ecosystem
python main.py analyze --run-dir runs/soma_v31_assimilated

# Benchmark chuẩn pass@1 + Test-Time Loop Scaling (8 -> 16 -> 24 -> 32 loops)
python main.py benchmark \
  --run-dir runs/soma_v31_ecosystem \
  --tasks lang_math --loop-sweep 8,16,24,32 --best-of 1 --limit 0 \
  --device cuda:0 --amp

# Benchmark Test-Time Compute maj@8 trên bản Thôn phệ gọn nhẹ (~1.78M)
python main.py benchmark \
  --run-dir runs/soma_v31_assimilated \
  --tasks lang_math --loops 24 --best-of 8 --limit 0 \
  --device cuda:0 --amp
```

### Bước 9 — Chạy Inference & Trò chuyện GOD Mode (Suy luận Sâu Preplay `+0` tham số)
```bash
# 9a. Kiểm tra suy luận từng bước + 2-Pass Self-Reflection trên đề Toán thật
python main.py reason \
  --run-dir runs/soma_v31_ecosystem --epoch math --data-mode real --data-dir data \
  --samples 5 --loops 24 --reflect --device cuda:0

# 9b. Chat tương tác GOD Mode (mạnh nhất: 24 loops + Deep Preplay + ACC Backtracking!)
python main.py chat \
  --run-dir runs/soma_v31_ecosystem --device cuda:0 --loops 24 --temp auto --deep

# 9c. Chat trên bản Siêu Gọn sau Thôn phệ (~1.78M, chạy cực nhanh cả trên CPU!)
python main.py chat \
  --run-dir runs/soma_v31_assimilated --device cpu --loops 24 --temp auto --deep

# 9d. Đọc sách / tài liệu toán siêu dài VRAM O(1) qua Gated DeltaNet + Episodic Spores
python main.py stream \
  --run-dir runs/soma_v31_assimilated --file path/to/math_textbook.txt --window-bytes 512 --save-spores
```

Lệnh GOD Mode & Sinh học trong lúc chat:
* `/talk <cell_id|all>` — Nói chuyện trực tiếp với 1 tế bào cụ thể (xem linh hồn DNA & ATP) hoặc quay lại toàn quần thể.
* `/listen colony` — Nghe lén cuộc tranh luận giữa 2 tế bào & xem câu *Living Utterance* theo tiến trình lịch đại (`PROTO → PIDGIN → CREOLE → ENGLISH`).
* `/deep on|off` — Bật/tắt **Hippocampal Preplay (4 nhánh) + Thought Apoptosis + ACC Backtracking** (`+0` tham số).
* `/reward [amt]` / `/penalize [amt]` — Thưởng/phạt ATP trực tiếp từ GOD (đồng thời đẩy nhanh tiến hóa ngôn ngữ về tiếng Anh).
* `/status`, `/lang`, `/loops <N>`, `/fast <tol|off>`, `/read <file>`, `/see <img>`, `/voice on|off`, `/teach <think> | <ans>`, `/addfact <fact>`, `/surgery`, `/sleep`.

### Chạy bộ kiểm thử tự động (`pytest`)
```bash
pytest -v tests/test_soma_v2.py tests/test_soma_v3.py tests/test_soma_v31.py tests/test_soma_v33_nca_eqr.py
```

---

## SOMA v3.3 — Chế độ Language-Only Equilibrium NCA Neural Tissue (`arXiv:2605.21488` + `arXiv:2609.36126`)

Mọc trực tiếp từ **1 Tế bào Mẹ Ngôn ngữ (`Cell 0`, `1,999,961` tham số gồm NCA Perception Engine)** thành **Mô Thần Kinh NCA `8` Tế bào Ngôn ngữ Chuyên biệt (`3,585,440 ≤ 5,000,000`)** — kết hợp **Hệ điểm hút tự trị (EqR)** + **Khuếch tán Laplacian cục bộ nhân quả** + **Cập nhật bất đồng bộ & Tự ngủ từng chunk** + **Hồ trạng thái `TissueReplayPool` & Tự chữa lành (Self-Healing)** + **8 Hành tinh Ngôn ngữ Backprop-Free B-E3**!

### Phương án A — Nâng cấp trực tiếp từ `runs/soma_v31_base` đã Pretrain sẵn *(Tiết kiệm ~2.5 giờ GPU!)*
```bash
# A1. Mọc 1 -> 8 Tế bào Ngôn ngữ NCA (Zero-Disruption Budding + Smooth EqR Annealing + State Replay Pool!)
PYTORCH_ALLOC_CONF=expandable_segments:True \
python main.py evolve \
  --resume runs/soma_v31_base --run-dir runs/soma_v33_lang_nca \
  --device cuda:1 --amp --data-mode real --data-dir data \
  --epochs language --steps-per-epoch 6000 --batch-size 48 --lr 6e-4 \
  --bptt-loops 8 --train-latent-steps 2 \
  --equilibrium --nca-tissue --tissue-cells 8 --max-tissue-cells 8 \
  --dashboard-host 127.0.0.1 --dashboard-port 28899

# A2. Tiến hóa 100% Backprop-Free B-E3 trên 8 Hành tinh Ngôn ngữ Thuần túy (`--domain language`)!
PYTORCH_ALLOC_CONF=expandable_segments:True \
python main.py ecosystem \
  --resume runs/soma_v33_lang_nca --run-dir runs/soma_v33_lang_eco \
  --device cuda:1 --amp --data-mode real --data-dir data \
  --domain language --evo-mode be3 --es-pairs 8 --be3-steps 8 \
  --slots 10 --generations 300 --batch-size 32 --rollouts-per-trial 4 \
  --eval-slots-per-gen 5 --eval-trials 4 \
  --lr 6.0e-4 --mutation-std 0.005 --migrate-every 3 --max-new-tokens 192 \
  --save-every 25 --dashboard-host 127.0.0.1 --dashboard-port 28899 --keep-dashboard

# A3. Chat GOD Mode với EqR Breadth Scaling (4 điểm khởi đầu ngẫu nhiên + NCA Diversity Pruning + Multi-Turn Memory!)
python main.py chat \
  --run-dir runs/soma_v33_lang_eco --device cuda:1 \
  --loops 24 --eq-breadth 4 --early-exit 0.04 --temp auto --deep
```

### Phương án B — Train Thuần Khiết Language-Only EqR + NCA Tissue Từ Step 0 *(Tốc độ tối đa trên H200, 0% LaTeX!)*
```bash
# B0. Tải trọn bộ 12 bộ Language SFT & Multi-Turn & <MEM> Grounding (gồm UltraChat-200k, OpenHermes-2.5, SlimOrca-Verbal, SQuAD-MEM!)
python main.py download-data --data-dir data --datasets language

# B1. Đóng gói corpus Thuần Tiếng Anh siêu sạch (8 nguồn: cosmopedia, fineweb_edu, dclm, simple_wiki, tinystories, ultrachat_prose, local_chat, local_sciq)
python main.py prepare-corpus \
  --sources language_only --max-mb 350 \
  --corpus-dir data/corpus_lang_only --data-dir data

# B2. Pretrain Base Tế bào Mẹ Thuần Equilibrium Reasoner (~2.5-3.5x nhanh hơn: Full-Graph Compile + Fused RMSNorm + Native GQA + Chunk-64 DeltaNet + H-Net 160 chunks + B256x2!)
PYTORCH_ALLOC_CONF=expandable_segments:True \
python main.py pretrain-lang \
  --config configs/language_nca_v33.yaml \
  --corpus-dir data/corpus_lang_only --chat-dir data --chat-mix 0.18 \
  --run-dir runs/soma_v33_lang_base \
  --device cuda:1 --amp --compile --preload-gpu \
  --steps 25000 --batch-size 256 --grad-accum 2 --seq-len 512 \
  --bptt-loops 8 --lr 2.5e-3 --warmup-steps 800 \
  --eval-every 1000 --save-every 5000 --equilibrium \
  --dashboard-host 127.0.0.1 --dashboard-port 28899

# B3. Chạy tiếp A1 (thay `--resume runs/soma_v33_lang_base`) -> A2 -> A3!
```
