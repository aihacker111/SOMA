# SOMA — Kiến Trúc Kỹ Thuật Chi Tiết (v0.7)

Kiến trúc phân tầng **CPU (`LoopedCell`) + RAM (`Engram O(1)`) + ROM (`Mini-RAG BM25`) + Thanh quản Neural tự tiến hóa** trong ngân sách chặt **≤ 5M tham số** (10 tế bào = `~4.48M`), hỗ trợ chạy **CUDA** (`--amp`, `--compile`) và **CPU** (cùng **MPS**).

---

## 1. Sơ đồ Phân hệ Mã nguồn (`soma/`)

```text
soma/
├── core/        # device.py, tokenizer.py, cell.py, engram.py, fsq_bus.py, organism.py
├── modalities/  # vision.py, vocal_tract.py, io.py
├── memory/      # hippocampus.py, mini_rag.py, translator.py
├── env/         # datasets.py, prover.py, universe.py, sandbox.py
├── training/    # evolution.py
└── interface/   # chat_session.py
```

---

## 2. Luồng Kiến trúc 3 Tầng Bộ nhớ & Đa giác quan

```mermaid
flowchart TD
    INP["Ảnh 32x32 + Văn bản / Câu hỏi"] --> VIS["modalities/vision.py (~38K, Cached)"]
    INP --> ROM["memory/mini_rag.py (ROM BM25 trên ổ cứng, 0 params)"]
    VIS --> HIP["memory/hippocampus.py (Ký ức <THINK> đã kiểm chứng)"]
    ROM & HIP --> TOK["core/tokenizer.py (128-token Vocab)"]
    TOK --> ENG["core/engram.py (RAM O(1) 2-gram + 3-gram ~148K)"]
    ENG & VIS --> RTR["Sparse Router (~9K) + Switch-MoE Load-Balancing"]

    RTR --> C1["core/cell.py: Cell A (~426K) — RoPE + QK-Norm + PonderNet"]
    C1 --> BUS["core/fsq_bus.py (64 ký hiệu nội bộ)"]
    BUS --> |"Gated Cross-Attn"| C2["core/cell.py: Cell B (~426K) — Deep Supervision + JEPA"]
    BUS --> BROCA["Cell 0 Broca Neural Translator + memory/translator.py"]

    C1 & C2 --> OUT["<THINK> Reasoning Trace + <ANS> Output"]
    C1 & C2 --> VOC["modalities/vocal_tract.py (~8.8K) -> Sóng âm 16kHz .wav (0 TTS)"]
    OUT --> SB["env/sandbox.py (OOD / Lean 4 / MBPP / ARC / DNA)"]
    SB --> |"PASS"| HIP
    SB --> |"FAIL (2-Pass Reflection)"| TOK
    SB --> EVO["training/evolution.py (Mitosis / Tournament / Apoptosis / Sleep STaR)"]
```

---

## 3. Phân bổ Tham số Chính xác (`~649K → ~4.48M ≤ 5M`)

| Phân hệ | File | Tham số |
|---|---|---|
| **Vision Encoder** | `modalities/vision.py` | `38,336` |
| **Symbol Embeddings (tied LM Head)** | `core/organism.py` | `16,384` |
| **Engram RAM (O(1) Hashed N-gram)** | `core/engram.py` | `147,840` |
| **Sparse Router (Load-Balanced)** | `core/organism.py` | `8,906` |
| **FSQ Language Bus (64 symbols)** | `core/fsq_bus.py` | `2,956` |
| **Warm Neural Vocal Tract (0 TTS)** | `modalities/vocal_tract.py` | `8,784` |
| **Meta-Surgeon Policy (Self-Surgery)** | `core/surgeon.py` | `3,415` |
| **Mỗi `LoopedCell` (CPU)** | `core/cell.py` | **`425,697`** |
| **1 Tế bào (Đơn bào + Engram RAM)** | — | **`652,446`** *(Brain `505K` + RAM `148K`)* |
| **10 Tế bào (Trần cứng)** | — | **`4,483,719` (≤ 5,000,000)** *(BPE 2K: `~4.73M ≤ 5M`)* |
| **Mini-RAG Truth Store (ROM)** | `memory/mini_rag.py` | **`0`** *(lưu file ngoài `truth_rom.jsonl`)* |
