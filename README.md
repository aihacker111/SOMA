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

## 🚀 Quy trình Huấn luyện, Tiến hóa & Thôn phệ Nội cộng sinh (SOMA v3.0)

### 1. Kiểm tra ngân sách tham số & kiến trúc
```bash
python main.py inspect --device cpu --data-mode synthetic
```

### 2. Tải dữ liệu Language + Super-Math ONLY & đóng gói Byte Corpus (ZERO BPE)
```bash
# Mặc định `--datasets lang_math` chỉ tải 14 bộ Language Mẹ (8) + Super-Math Con (6) — ZERO code/physics/bio/lean!
python main.py download-data --data-dir data --datasets lang_math

# Mặc định đóng gói raw UTF-8 thuần Ngôn ngữ + Toán (`cosmopedia,fineweb_edu,tinystories,finemath,local_chat`)
python main.py prepare-corpus --corpus-dir data/corpus_lang_math --data-dir data --max-mb 0
```
*(Tùy chọn nâng cao: thêm `openwebmath,local_math` vào `--sources` để tăng đậm toán ngay từ Phase 1, hoặc dùng `--datasets all` nếu muốn mở rộng sang code/vật lý/sinh học về sau.)*

### 2b. (MỚI SOMA v3.1) Tìm Nghiệm Kiến trúc Gốc Tối ưu bằng First-Principles (Không chọn bừa layer/loop!)
```bash
python main.py arch-search \
  --data-mode real --data-dir data \
  --steps-per-candidate 120 --batch-size 24 --max-params 5000000 \
  --out-config configs/optimal_lang_math.yaml --device cuda:0 --amp
```

### 3. Giai đoạn 1 — Đúc Base Tế bào Mẹ Ngôn ngữ (Backprop Pretrain + Live 3D Web tùy chọn)
```bash
python main.py pretrain-lang \
  --config configs/optimal_lang_math.yaml \
  --corpus-dir data/corpus_lang_math --chat-dir data --chat-mix 0.12 \
  --run-dir runs/soma_v31_base \
  --device cuda:0 --amp --compile \
  --steps 12000 --batch-size 128 --grad-accum 2 --seq-len 512 \
  --loops 16 --bptt-loops 8 --max-cells 5 --lr 2.0e-3 --warmup-steps 400 \
  --dashboard-host 0.0.0.0 --dashboard-port 8080
```

### 3b. Rèn SFT + Process GRPO cho Base (để thành thạo `<THINK>/<ANS>` & `<PY>` trước khi thả ra 8 Hành tinh)
```bash
python main.py evolve \
  --resume runs/soma_v31_base --run-dir runs/soma_v31_sft_base \
  --device cuda:0 --amp --data-mode real --data-dir data \
  --epochs language,math --steps-per-epoch 2500 --batch-size 48 \
  --loops 16 --bptt-loops 8 --target-cells 2 --max-cells 5 \
  --train-latent-steps 2 --grpo-steps 250 --grpo-group 4 \
  --dashboard-host 0.0.0.0 --dashboard-port 8080
```

### 4. Giai đoạn 2 — Hệ sinh thái 8 Hành tinh × 10 Slot Quy mô H200 (+ Batched Proof DPO + Resume + Live 3D Web)
```bash
# Mức chuẩn H200 (~1-2h): 400 thế hệ x 16 DPO steps x batch 32 x 2 batched rollouts/trial (checkpoint mỗi 25 gen!)
python main.py ecosystem \
  --resume runs/soma_v31_sft_base --run-dir runs/soma_v31_ecosystem \
  --device cuda:0 --amp --data-mode real --data-dir data \
  --slots 10 --generations 400 --batch-size 32 --rollouts-per-trial 2 \
  --eval-slots-per-gen 5 --eval-trials 4 --dpo-steps 16 --migrate-every 3 \
  --save-every 25 --dashboard-host 0.0.0.0 --dashboard-port 8080 --keep-dashboard
```
*(Chạy sâu/qua đêm: tăng `--generations 1000 --batch-size 48 --rollouts-per-trial 4 --eval-slots-per-gen 10 --eval-trials 6 --dpo-steps 24`; nếu ngắt giữa chừng chỉ cần thêm `--resume-ecosystem runs/soma_v31_ecosystem` để chạy tiếp đúng thế hệ đang dở! Xem demo 3D ngay trên máy local: `python main.py observatory --port 8080 --demo`.)*

### 5. Giai đoạn 3 — Thôn phệ Nội cộng sinh (`5 tế bào 4.74M -> 1 Tế bào Mẹ + Plasmid Ti thể ~1.78M`)
```bash
python main.py assimilate \
  --resume runs/soma_v3_lang_math_colony \
  --run-dir runs/soma_v3_mother_assimilated \
  --device cuda:0 --amp \
  --data-mode real --data-dir data \
  --epochs language,math \
  --steps 600 --batch-size 24 --loops 16 \
  --plasmid-rank 12 --ewc-lambda 0.08 --max-lang-degrade 0.12
```

### 6. Trò chuyện Chế độ GOD & Suy luận Sâu Preplay (`+0` tham số)
```bash
python main.py chat --run-dir runs/soma_v3_colony --device cpu
```
Lệnh GOD Mode & Sinh học trong terminal:
* `/talk <cell_id|all>` — Nói chuyện trực tiếp với 1 tế bào cụ thể (xem linh hồn DNA & ATP) hoặc quay lại toàn quần thể.
* `/listen colony` — Nghe lén cuộc tranh luận giữa 2 tế bào & xem câu *Living Utterance* theo tiến trình lịch đại (`PROTO → PIDGIN → CREOLE → ENGLISH`).
* `/deep on|off` — Bật/tắt **Hippocampal Preplay (4 nhánh) + Thought Apoptosis + ACC Backtracking** (`+0` tham số).
* `/reward [amt]` / `/penalize [amt]` — Thưởng/phạt ATP trực tiếp từ GOD (đồng thời đẩy nhanh tiến hóa ngôn ngữ về tiếng Anh).
* `/status`, `/lang`, `/loops <N>`, `/fast <tol|off>`, `/read <file>`, `/see <img>`, `/voice on|off`, `/teach <think> | <ans>`, `/addfact <fact>`, `/surgery`, `/sleep`.

### 7. Phân tích Quần thể, Nhật ký Ngôn ngữ & Chấm điểm Chuẩn (Language + Math)
```bash
python main.py analyze --run-dir runs/soma_v3_mother_assimilated
python main.py benchmark \
  --run-dir runs/soma_v3_mother_assimilated \
  --tasks lang_math \
  --loop-sweep 8,16,24 --limit 200 --device cuda:0 --amp
```

### 8. Chạy toàn bộ bộ kiểm thử tự động (`25/25 pytest`)
```bash
pytest -v tests/test_soma_v2.py tests/test_soma_v3.py
```
