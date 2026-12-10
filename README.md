# 🧬 SOMA — Self-Organizing Multicellular Architecture (v0.8)

**CPU (`Looped Cells`) + RAM (`Engram O(1)`) + ROM (`Mini-RAG Truth Store`) + Warm Self-Evolved Neural Voice (≤ 5M Cap)**

[![Params](https://img.shields.io/badge/Total%20Cap-10%20Cells%20%3D%204.48M%20%E2%89%A4%205M-brightgreen)]()
[![Memory](https://img.shields.io/badge/Memory-Looped%20CPU%20%7C%20Engram%20RAM%20%7C%20Mini--RAG%20ROM-blue)]()
[![Voice](https://img.shields.io/badge/Voice-Warm%20Self--Evolved%20Vocal%20Tract%20(0%20TTS)-red)]()
[![Datasets](https://img.shields.io/badge/Real%20Data-13.6K%20SciQ%20%7C%20Feynman%20%7C%20MiniF2F%20%7C%20ARC%20%7C%20MBPP%20%7C%20DNA-blueviolet)]()
[![Devices](https://img.shields.io/badge/Device-CUDA%20(%2Bcompile)%20%7C%20CPU%20%7C%20MPS-orange)]()

> **SOMA v0.7** tách rõ 3 tầng nhận thức giống kiến trúc máy tính & não sinh học để giữ **tổng 10 tế bào ≤ 5M tham số (`~4.48M`)** mà vẫn giàu tri thức:
> * **CPU (`LoopedCell`):** Chuyên tư duy lặp, suy luận `<THINK>`, giao tiếp FSQ và cảm giác nội sinh.
> * **RAM (`EngramConditionalMemory`):** Bảng bộ nhớ băm 2-gram + 3-gram truy vấn **$O(1)$ gần như 0 FLOPs** có cổng lọc ngữ cảnh.
> * **ROM (`MiniRAGTruthStore`):** Kho fact chuẩn lưu file ngoài (`truth_rom.jsonl`) truy vấn BM25 < 0.2ms, không bao giờ làm tràn não 5M.
> * **Thanh quản ấm tự tiến hóa (`soma/vocal_tract.py`):** 0 TTS ngoài, tự học giọng nói bằng Multi-Resolution STFT.

---

## ✨ Tính năng nổi bật (v0.6)

* 🎙️ **Giọng nói 100% Tự Tiến hóa (`soma/vocal_tract.py` — ZERO external TTS):**
  * **Không dùng** `say`, `espeak`, `pyttsx3` hay bất kỳ model TTS dựng sẵn nào.
  * Chính bộ não sinh 8 tín hiệu cơ thanh quản (`f0`, `voicing`, 3 cộng hưởng **Formant `F1/F2/F3`**, `openness`, `frication`, `energy`) → tổng hợp trực tiếp sóng âm **16 kHz `.wav`** thuần PyTorch, điều biến cao độ & âm lượng theo **cảm xúc nội sinh thật**.
  * **Tai nghe khả vi (Multi-Resolution STFT):** Tự nghe lại giọng mình vừa phát và tối ưu gradient từ bập bẹ → nguyên âm/phụ âm → giọng nói riêng *(hỗ trợ thả thêm file `.wav` giọng người thật vào `data/speech_wavs/<từ>/*.wav` như Google Speech Commands / LJSpeech để bắt chước!)*.
* 🚀 **Quy trình Train xịn trên GPU CUDA → Mang về Laptop Chat (`scripts/train_cuda_full.sh`):**
  * Train trọn bộ 6 dataset thật (**SciQ 11.6K**, **AI Feynman**, **MiniF2F Lean 4**, **ARC-AGI**, **MBPP**, **E. coli DNA**) + tiến hóa giọng nói trên GPU CUDA (Colab/Kaggle/RunPod/NVIDIA), rồi copy thư mục `runs/cuda_full_v06/` về máy cá nhân chạy `python main.py chat --voice`.

---

## 📁 Cấu trúc Dự án (Modular Architecture)

```text
SOMA/
├── main.py                       # CLI: download-data | inspect | evolve | reason | chat | analyze
├── README.md                     # Hướng dẫn cài đặt & chạy (CUDA / CPU)
├── IDEA.md                       # Tầm nhìn & ý tưởng tiến hóa ALife → Nhà khoa học
├── ARCHITECTURE.md               # Kiến trúc kỹ thuật CPU + RAM + ROM (≤ 5M)
├── requirements.txt              # Thư viện Python
├── configs/
│   └── default.yaml              # Cấu hình siêu tham số mặc định
├── scripts/
│   └── train_cuda_full.sh        # Pipeline 5 giai đoạn train full trên GPU CUDA
├── data/                         # 6 bộ Dataset khoa học thật (13,682 mẫu)
├── voices_demo/                  # File .wav mẫu giọng nói tự tiến hóa
└── soma/
    ├── __init__.py
    ├── core/                     # Lõi não (CPU Looped + RAM Engram + FSQ Bus + Meta-Surgeon)
    │   ├── bpe_tokenizer.py      # Subword BPE Tokenizer (2,048-4,096 vocab)
    │   ├── device.py             # CUDA (+AMP/+compile) / CPU / MPS
    │   ├── tokenizer.py          # 128-token Byte/Symbol (<THINK>/<ANS>/<MEM>/<ERR>/<TRANS>)
    │   ├── cell.py               # LoopedCell (RoPE + QK-Norm + Cross-Attn + PonderNet)
    │   ├── engram.py             # Engram O(1) Hashed N-gram RAM
    │   ├── fsq_bus.py            # Kênh giao tiếp rời rạc FSQ (64 ký hiệu)
    │   ├── surgeon.py            # MetaSurgeonPolicy (Level 1+2 tự mổ não + Rollback an toàn)
    │   └── organism.py           # EvoOrganism (1→10 tế bào, Sparse Router, Reflection, Broca)
    ├── modalities/               # Giác quan & Phát âm
    │   ├── vision.py             # Tiny Visual Patch Encoder (~38K, cached)
    │   ├── vocal_tract.py        # Warm Differentiable Neural Vocal Tract (0 external TTS)
    │   └── io.py                 # Đọc ảnh PNG/JPG, /screen, /cam, /listen micro
    ├── memory/                   # Trí nhớ ngoài (ROM + Hippocampus + Biên dịch)
    │   ├── hippocampus.py        # Shared Hippocampus Verified <THINK> Pool
    │   ├── mini_rag.py           # Mini-RAG BM25 Ground-Truth ROM (`truth_rom.jsonl`)
    │   └── translator.py         # Statistical Decoder & Reasoning Trace Formatter
    ├── env/                      # Vũ trụ Khoa học, Dataset thật & Sandbox
    │   ├── datasets.py           # Tải & nạp SciQ, AI Feynman, MiniF2F, ARC, MBPP, DNA, WAV
    │   ├── prover.py             # Mini-Mathlib / Lean 4 Kernel + Goal-State Graph
    │   ├── universe.py           # Vũ trụ 7 kỷ nguyên đa phương thức
    │   └── sandbox.py            # AST-Safe Sandbox (OOD, Lean 4, MBPP, ARC/DNA) + Library
    ├── training/                 # Động cơ Tiến hóa & Huấn luyện
    │   └── evolution.py          # Mitosis, Tournament, Apoptosis, Sleep STaR Replay
    └── interface/                # Giao diện Tương tác Terminal
        └── chat_session.py       # Interactive Mind (/see, /screen, /voice, /teach, /addfact, /sleep)
```

---

## 🛠️ Cài đặt

Yêu cầu **Python 3.10+**:

```bash
cd ~/Desktop/SOMA
python3 -m venv .venv
source .venv/bin/activate      # macOS / Linux
```

### Chế độ **CPU** (hoặc macOS)
```bash
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux/Windows CPU
# Trên macOS: pip install torch
pip install -r requirements.txt
```

### Chế độ **NVIDIA GPU (CUDA)**
```bash
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

---

## 🚀 Hướng dẫn Chạy với Dataset Thật (CUDA & CPU)

### Bước 1: Tải toàn bộ 5 bộ Dataset Khoa học Thật (~5–10 MB)
```bash
python main.py download-data
```

### Bước 2: Kiểm tra kiến trúc & dataset thật đã nạp
```bash
python main.py inspect --device cpu --data-mode real      # hoặc --device cuda
```

### Bước 3: Train FULL Datasets trên GPU CUDA (Language-First → Khoa học, tạm tắt Voice)
Để đạt chất lượng ngôn ngữ & suy luận cao nhất (đúng chuẩn Chinchilla ~490M tokens, BPE 2,048 từ, 10 tế bào vẫn `~4.73M ≤ 5M`), copy thư mục `SOMA` lên **Google Colab / Kaggle / RunPod / Server NVIDIA GPU** và chạy:
```bash
pip install -r requirements.txt
bash scripts/train_full_datasets.sh
```
*(Script tự chạy trọn bộ 3 pha: **Pha 1** Pretrain ngôn ngữ trên `TinyStories + Simple Wiki + FineWeb-Edu` với `train.bin` memmap + `--amp --compile` → **Pha 2** SFT trên toàn bộ 11,679 mẫu `SciQ` + Mini-RAG ROM → **Pha 3** Tiến hóa đa bào trên `AI Feynman + MiniF2F Lean 4 + E. coli DNA + ARC-AGI + MBPP`.)*

Sau khi train xong, copy thư mục `runs/full_final_v08/` về máy Mac/laptop rồi chat trực tiếp:
```bash
python main.py chat --run-dir runs/full_final_v08 --device cpu
```

Hoặc chạy thủ công từng bước:
```bash
# 1. Chuẩn bị corpus pretraining & train BPE 2,048 từ (đặt --max-mb 0 để tải FULL)
python main.py prepare-corpus --sources tinystories,simple_wiki,fineweb_edu --max-mb 500 --vocab-size 2048

# 2. Pha 1: Pretrain ngôn ngữ thuần tốc độ tối đa trên CUDA
python main.py pretrain-lang --device cuda --amp --compile --steps 15000 --batch-size 64 --grad-accum 2 --seq-len 256 --run-dir runs/full_s1_pretrain

# 3. Pha 2 & 3: Nối tiếp (--resume) sang SFT SciQ & Tiến hóa 5 mảng khoa học
python main.py evolve --device cuda --amp --resume runs/full_s1_pretrain --data-mode real --epochs language,math,proof,physics,biology,cs --steps-per-epoch 600 --batch-size 64 --run-dir runs/full_final_v08
```

#### Giai đoạn 1 — Nuôi Cell 0 (Broca Ngôn ngữ trên SciQ) + phân bào sang Toán & Vật lý (AI Feynman):
```bash
# Trên GPU CUDA (khuyến nghị bật --amp):
python main.py evolve \
  --device cuda --amp \
  --data-mode real \
  --epochs language,math,physics \
  --steps-per-epoch 300 \
  --batch-size 64 \
  --loops 6 \
  --max-cells 10 \
  --run-dir runs/stage1_real

# Hoặc trên CPU (gọn nhẹ):
python main.py evolve \
  --device cpu \
  --data-mode real \
  --epochs language,math,physics \
  --steps-per-epoch 80 \
  --batch-size 16 \
  --loops 4 \
  --max-cells 10 \
  --run-dir runs/stage1_real
```

#### Giai đoạn 2 — Nối tiếp (`--resume`) sang MiniF2F Lean 4, E. coli DNA, ARC-AGI & MBPP Python:
```bash
python main.py evolve \
  --device cuda --amp \
  --resume runs/stage1_real \
  --data-mode real \
  --epochs proof,biology,cs \
  --steps-per-epoch 400 \
  --batch-size 64 \
  --loops 6 \
  --run-dir runs/stage2_real
```

*(Bạn cũng có thể dùng `--data-mode hybrid` để trộn 70% dataset thật + 30% mô phỏng tham số hóa, hoặc `--data-mode synthetic` khi chạy hoàn toàn offline.)*

### Bước 4: Xem Reasoning từng bước + Hippocampus + 2-Pass Self-Reflection + Bản dịch Tiếng Anh
```bash
python main.py reason --run-dir runs/stage2_real --epoch proof --data-mode real --samples 3 --reflect --device cpu
python main.py reason --run-dir runs/stage2_real --epoch cs --data-mode real --samples 3 --reflect --device cuda
```

### Bước 5: Tương tác trực tiếp trên Terminal (Ngôn ngữ + Reasoning + Vision + Giọng nói + Dạy trực tiếp!)
```bash
# Mở phiên trò chuyện tương tác trên Terminal (có giọng nói TTS với --voice)
python main.py chat --run-dir runs/live_demo --device cpu --voice
# (Hoặc trên CUDA: --device cuda)
```
Trong terminal chat, bạn có thể dùng các lệnh:
* Gõ trực tiếp câu hỏi/lời nhắn để trò chuyện và xem **cảm giác nội sinh, Loop Trace, FSQ, Broca Neural Translation, `<THINK>` và `<ANS>`**.
* `/see <ảnh.png>` — cho mắt VLM xem một file ảnh thật.
* `/screen` — cho mắt VLM chụp và nhìn màn hình máy tính hiện tại.
* `/cam` — cho mắt VLM nhìn 1 khung hình webcam trực tiếp.
* `/voice on | off` — bật/tắt **Giọng nói tự tiến hóa `.wav`** sinh trực tiếp từ Thanh quản Thần kinh của SOMA (**0 TTS ngoài**, tự lưu file vào `runs/.../voices/`).
* `/listen` — nói chuyện qua micro (nếu đã cài `SpeechRecognition`).
* `/teach <suy luận> | <đáp án>` — **dạy trực tiếp** cho SOMA học ngay lập tức & ghi vào Shared Hippocampus!
* `/addfact <sự thật chuẩn>` — ghi thêm **fact vĩnh viễn vào Mini-RAG ROM (`truth_rom.jsonl`)** mà không tốn tham số não!
* `/surgery` — kiểm tra tỷ lệ neuron chết và chạy phẫu thuật tái sinh neuron SwiGLU (*Level-2 ReDo*).
* `/sleep` — kích hoạt Chu kỳ Ngủ (Sleep STaR Replay) & lưu checkpoint.

### Bước 6: Phân tích Từ điển Ngôn ngữ Tế bào, Ký ức Hippocampus & Sổ tay Tri thức
```bash
python main.py analyze --run-dir runs/stage2_real
```

---

## 📖 Tài liệu Dự án
* [IDEA.md](./IDEA.md) — Tầm nhìn & nguyên lý tiến hóa ALife → Nhà khoa học.
* [ARCHITECTURE.md](./ARCHITECTURE.md) — Chi tiết kiến trúc kỹ thuật `492K → 4.32M ≤ 5M`.
* [configs/default.yaml](./configs/default.yaml) — Cấu hình siêu tham số mặc định.
