# SOMA v3.0 — Kiến Trúc Kỹ Thuật Chi Tiết

Kiến trúc sinh vật đa bào **Tokenizer-Free (ZERO BPE)** tiến hóa theo sinh học tự nhiên trong ngân sách cứng **≤ 5,000,000 tham số** (`1 tế bào gốc = 1,759,955` → `5 tế bào quần thể = 4,737,495` → **1 tế bào Mẹ Nội cộng sinh + 4 Plasmid Ti thể = `~1,780,695`**, giảm **62.4%** kích thước).

---

## 1. Luồng Xử lý Quần thể Bất đối xứng, Ngôn ngữ GOD & Nội cộng sinh

```mermaid
flowchart TD
    INP["Ảnh 32x32 + Raw UTF-8 Bytes (280 symbols) + Causal <LATENT> Slots (+0 params)"] --> VIS["TinyVisionEncoder (55,936)"]
    INP --> EMB["Raw Byte Embedding (53,760, tied LM head) + Engram O(1) RAM (254,528)"]
    EMB --> PRE["Causal Sensory Prelude (FlashAttn + Gated DeltaNet)"]
    PRE --> HNET["HNetByteRouter (25,154): PAD-Masked Strictly-Causal ~4x Chunking"]
    HNET & VIS --> RTR["Sparse Colony Router (12,677) + Tier-3 Episodic Spores (0 params)"]

    RTR --> C1["Round 1: Cell A (744,385) — Full Prompt | DNA/ATP + mHC-2 + DeltaNet[ends]"]
    RTR --> C2["Round 1: Cell B (744,385) — Masked Odd Chunks (Asymmetric Colony)"]
    C1 & C2 --> BUS["PQ Visual + Diachronic GOD Bus (52,848): 8^4=4,096 Glyphs + Living Utterance"]
    BUS --> |"Global Workspace + Spores"| C1R2["Round 2: Cell A Cross-Attn Debate"]
    BUS --> |"Global Workspace + Spores"| C2R2["Round 2: Cell B Cross-Attn Debate"]
    C1R2 & C2R2 --> QUORUM["Confidence Quorum + Epigenetic Mitochondrial Plasmids (~5.2K/plasmid)"]

    QUORUM --> DECHUNK["Strictly-Causal H-Net EMA Dechunker"]
    DECHUNK --> CODA["Motor Coda (FlashAttn + Gated DeltaNet) -> Next-Byte + MTP (x_{t+2})"]
    CODA --> PREPLAY["0-Param Deep Thinking: Hippocampal Preplay + Thought Apoptosis + ACC Backtrack"]
    PREPLAY --> SB["Isolated Subprocess Sandbox (PoT / Arithmetic / AST / MBPP / Lean 4)"]
    SB --> EVO["Evolution + Endosymbiosis (ATP Lifecycle | GOD Ramp | Process GRPO | Fisher EWC + SVD)"]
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
| **PQ Visual + Diachronic GOD Bus (`8^4 = 4,096` glyphs + Living Utterance GRU)** | `soma/core/emergent_bus.py` | `52,848` |
| **Variational Empowerment Organ (Social + PAD-masked Memory + Tool)** | `soma/core/empowerment.py` | `25,344` |
| **Warm Neural Vocal Tract (0 external TTS)** | `soma/modalities/vocal_tract.py` | `12,880` |
| **Meta-Surgeon Policy (14-dim LP + Empowerment)** | `soma/core/surgeon.py` | `3,511` |
| **Final RMSNorm** | `soma/core/organism.py` | `192` |
| **Mỗi `LoopedCell` (DeltaNet[ends] + mHC-2 + JEPA + Verifier + DNA/ATP)** | `soma/core/cell.py` | **`744,385`** |
| **Mỗi `MitochondrialPlasmid` (rank=12, tạo lúc Endosymbiosis)** | `soma/core/genome.py` | **`5,185`** *(0 trước khi thôn phệ)* |
| **Tổng 1 Tế bào (Day-0 Stem)** | — | **`1,759,955`** |
| **Tổng 5 Tế bào Quần thể (Trần cứng)** | — | **`4,737,495` (≤ 5,000,000)** |
| **Tổng 1 Tế bào Mẹ Sau Thôn phệ (+4 Mitochondrial Plasmids)** | `soma/training/endosymbiosis.py` | **`1,780,695` (-62.4% vs 5 tế bào)** |
| **Tier-3 Episodic Spore Bank + Mini-RAG ROM + Hippocampus** | `soma/memory/` | **`0`** *(lưu ngoài RAM/đĩa)* |
| **DNA/ATP + Causal COCONUT + Variable Loops + Preplay + ACC Backtracking** | `soma/core/genome.py`, `preplay.py` | **`+0`** *(không tăng tham số tế bào)* |

---

## 3. Các Bảo chứng Toán học, Nhân quả & Chống Rò rỉ (Audit v3.0)

1. **Strictly-Causal COCONUT `<LATENT>` Slots (`+0` params):** Khác với lỗi nối vector cuối chuỗi dễ rò rỉ đáp án tương lai, SOMA v3.0 chèn `train_latent_steps` thẻ `<LATENT>` ngay sau prompt trong cả `universe.sample_batch` (mask target `-100`) lẫn `generate_with_reasoning` / `generate_batch_rollouts`. Thay đổi mọi byte đáp án sau `<LATENT>` cho sai số logits tiền tố `0.00e+00`.
2. **Asymmetric Colony Causality & Confound-Free Causal Bus KL:** Khi `asymmetric_colony=True`, chỉ các chunk lẻ trong phần prompt của Cell B bị che (`n_vis < pos <= summary_idx`), không bao giờ nhìn lén tương lai (`prefix_diff < 1e-5`). Hàm `measure_causal_bus_kl` đo trực tiếp hiệu ứng nhân quả `KL(p_real || p_counterfactual)` khi xáo trộn/triệt tiêu thông điệp `bt_a` từ Cell A.
3. **Diachronic GOD Grounding (Zero Answer Leak):** Hàm `compute_god_alignment_loss` chỉ đọc các byte khái niệm/prompt đã lọc sạch thẻ `<MEM>` và thẻ hệ thống (`_strip_prompt_tags`), hoàn toàn cách ly khỏi đáp án `<ANS>`. Cường độ tiếp xúc GOD tăng dần (`0.0 → 1.0`), đưa ngôn ngữ từ `proto → pidgin → creole → english`.
4. **PAD-Masked Memory Empowerment & Real Subprocess Process Rewards:** Memory Empowerment gom trung bình strictly trên `valid_byte_mask` theo điểm giữa độ dài thật của từng mẫu (`pad_diff < 1e-4`), triệt tiêu nhiễu `<PAD>`. Tool/Process Empowerment và Dopamine TD GRPO dùng `evaluate_process_steps` chạy Python/số học/AST thật trong subprocess cách ly có timeout + giới hạn bộ nhớ, kèm giảm biên độ lợi thế (`0.25×`) trên nhóm cold-start all-fail để không củng cố đáp án sai.
5. **Apoptosis Router-Slot Alignment & Atomic Endosymbiosis Rollback:** Khi một tế bào chết rụng tự nhiên (`--eco-selection`), hàng trọng số `router[-1]` và chỉ số bảo vệ `protected_cells` / `protected_until` được dịch chuyển chính xác theo chỉ số tế bào sống sót (Root Cell 0 bất tử). Trong `assimilate`, toàn bộ trạng thái quần thể được chụp bản sao trước khi nén; nếu mất mát ngôn ngữ trên tập held-out vượt `max_lang_degrade`, hệ thống rollback nguyên tử 100% về Quần thể ban đầu.
