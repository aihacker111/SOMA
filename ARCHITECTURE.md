# SOMA v2.0 — Kiến Trúc Kỹ Thuật Chi Tiết

Kiến trúc sinh vật đa bào **Tokenizer-Free (ZERO BPE)** hoạt động trong ngân sách cứng **≤ 5,000,000 tham số** (`1 tế bào = 1,727,027` → `5 tế bào = 4,704,567`).

---

## 1. Luồng Xử lý Đa bào & 3 Tầng Trí nhớ Vô hạn

```mermaid
flowchart TD
    INP["Ảnh 32x32 + Chuỗi Raw UTF-8 Bytes (280 symbols)"] --> VIS["TinyVisionEncoder (~56K)"]
    INP --> EMB["Raw Byte Embedding (54K, tied LM head) + Engram O(1) RAM (255K)"]
    EMB --> PRE["Causal Sensory Prelude (FlashAttn + Gated DeltaNet)"]
    PRE --> HNET["HNetByteRouter (~25K): PAD-Masked Strictly-Causal ~4x Chunking"]
    HNET & VIS --> RTR["Sparse Colony Router (~13K) + Tier-3 Episodic Spore Retrieval (0 params)"]

    RTR --> C1["Round 1: Cell A (744K) — mHC-2 + FlashAttn + DeltaNet[ends]"]
    RTR --> C2["Round 1: Cell B (744K) — mHC-2 + FlashAttn + DeltaNet[ends]"]
    C1 & C2 --> BUS["PQ Visual Self-Reading Bus (~20K, 8^4=4,096 core glyphs)"]
    BUS --> |"Global Workspace + Spores"| C1R2["Round 2: Cell A Cross-Attn Debate"]
    BUS --> |"Global Workspace + Spores"| C2R2["Round 2: Cell B Cross-Attn Debate"]
    C1R2 & C2R2 --> QUORUM["Per-Token Confidence Quorum + Self-Verifier (non-PAD)"]

    QUORUM --> DECHUNK["Strictly-Causal H-Net EMA Dechunker"]
    DECHUNK --> CODA["Motor Coda (FlashAttn + Gated DeltaNet) -> Next-Byte + MTP (x_{t+2})"]
    CODA --> SB["Isolated Subprocess Sandbox (PoT / MBPP / OOD / Native Lean 4)"]
    SB --> EVO["Evolution Engine (Held-Out Tournament, Momentum-Preserving Muon, Controlled Surgery)"]
```

---

## 2. Phân bổ Tham số Chính xác (Verified `main.py inspect`)

| Phân hệ | File | Tham số |
|---|---|---|
| **Shared Vision Encoder** | `soma/modalities/vision.py` | `55,936` |
| **Raw Byte Embeddings (tied LM Head, vocab=280)** | `soma/core/organism.py` | `53,760` |
| **H-Net Dynamic Byte Router** | `soma/core/hnet_sensory.py` | `25,154` |
| **Prelude + Coda Shell (FlashAttn + DeltaNet)** | `soma/core/organism.py` | `493,972` |
| **MTP 2-Step Lookahead (`x_{t+2}`)** | `soma/core/organism.py` | `24,768` |
| **Engram RAM (O(1) Hashed 2-byte + 3-byte)** | `soma/core/engram.py` | `254,528` |
| **Sparse Colony Router** | `soma/core/organism.py` | `12,677` |
| **PQ Visual Script Bus (`8^4 = 4,096` core glyphs)** | `soma/core/emergent_bus.py` | `19,920` |
| **Variational Empowerment Organ** | `soma/core/empowerment.py` | `25,344` |
| **Warm Neural Vocal Tract (0 external TTS)** | `soma/modalities/vocal_tract.py` | `12,880` |
| **Meta-Surgeon Policy (14-dim LP + Empowerment)** | `soma/core/surgeon.py` | `3,511` |
| **Final RMSNorm** | `soma/core/organism.py` | `192` |
| **Mỗi `LoopedCell` (CPU: DeltaNet[ends] + mHC-2 + JEPA + Verifier)** | `soma/core/cell.py` | **`744,385`** |
| **Tổng 1 Tế bào (Day-0 Stem)** | — | **`1,727,027`** |
| **Tổng 5 Tế bào (Trần cứng)** | — | **`4,704,567` (≤ 5,000,000)** |
| **Tier-3 Episodic Spore Bank + Mini-RAG ROM** | `soma/memory/` | **`0`** *(lưu ngoài RAM/đĩa)* |

---

## 3. Các Bảo chứng Toán học & Tối ưu Tốc độ (Zero Accuracy Loss)

1. **H-Net PAD-Masking & Strictly Causal Dechunking:** Mọi ranh giới chunk, `ratio_loss` Hwang et al. (2025), `compression_ratio` và `overflow_pct` đều tính trên byte thật (`input_ids != PAD_ID`), đảm bảo độ lệch nhân quả `0.00e+00`.
2. **Exact Chunk-Level Inference Cache:** Vì Prelude và H-Net hoàn toàn nhân quả, khi byte mới sinh ra không mở chunk mới (`b_bound[:, -1] == 0`), tensor `pack.chunks` giống hệt bước trước → tái sử dụng trực tiếp `z_chunks` qua `dechunk + coda` (bỏ qua toàn bộ 16–24 vòng Colony trên ~75% số byte sinh ra với sai số logits `0`).
3. **DeltaNet Loop Schedule (`deltanet_loop_mode="ends"`):** Gated DeltaNet chạy ở Prelude, Coda, vòng đầu (đọc bộ nhớ $O(1)$) và vòng cuối (ghi bộ nhớ $O(1)$) của mỗi `LoopedCell`, cắt ~85% số phép `solve_triangular` trong khi bảo toàn streaming vô hạn.
4. **Exact Moonlight Muon Scaling:** `step_scale = 0.2 * sqrt(max(r, c))` cho cập nhật RMS chuẩn `0.20`, kết hợp `sync_hybrid_muon_optimizer` bảo toàn 100% momentum/Adam state qua phân bào và phẫu thuật.
5. **An toàn & Khoa học Trung thực:** Sandbox thực thi Python trong tiến trình con cách ly (`RLIMIT_*` + hard timeout), checkpoint tải bằng `weights_only=True` nghiêm ngặt (`--allow-migrate` khi cần di trú), tách sạch MiniF2F Valid/Test & MBPP Train/Test, tắt ROM/Hippocampus khi chấm điểm Sandbox.
