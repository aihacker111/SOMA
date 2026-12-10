# SOMA — Tầm Nhìn & Ý Tưởng Cốt Lõi (v0.3)

> **Từ một tế bào ~500K tham số đến một Nhà Khoa Học Đa Bào (≤ 5M tham số) tự tiến hóa, tự sáng tạo ngôn ngữ nội bộ có bộ biên dịch tiếng Anh, chia sẻ ký ức suy luận `<THINK>` giữa các tế bào qua Shared Hippocampus, tự phản tư 2 lượt, và khám phá các định luật Toán học – Chứng minh Lean 4 (Mini-Mathlib) – Vật lý – Sinh học – Khoa học Máy tính.**

---

## 1. Nguồn cảm hứng sinh học (Artificial Life → Scientific Intelligence)

```
Hạt & Quy luật ──▶ Đơn bào (~492K) ──▶ Đa bào chuyên hóa (≤ 5M) ──▶ Trí tuệ tập thể & Tự phản tư
```

**SOMA** đưa tiến hóa sinh học vào trực tiếp kiến trúc của một **VLM siêu nhỏ**:
* Khởi đầu từ **1 tế bào ~492K tham số**, tự phân bào tiến hóa tối đa lên **10 tế bào (~4.32M ≤ 5M)**.
* Không phụ thuộc LLM khổng lồ bên ngoài; chạy được ngay trên **CPU** cá nhân hoặc **CUDA GPU**.
* Học trên **Vũ trụ Khoa học Tham số hóa 5 Kỷ nguyên** (hàng nghìn bài toán sinh ngẫu nhiên chống học vẹt + Mini-Mathlib Lean 4).

---

## 2. Sáu trụ cột kiến trúc của SOMA v0.3

1. **Looped Transformer Tế Bào thế hệ mới (~426K/tế bào):**
   * **Multi-Head Self-Attention** với **RoPE** + **QK-Norm** + **SwiGLU**.
   * **Post-Loop RMSNorm + Residual Damping** giúp suy nghĩ lặp 16–32 vòng luôn ổn định biên độ.
   * **PonderNet Halting Prior** (dừng sớm ở bài dễ, lặp sâu ở bài khó) + **Deep Supervision** (giám sát cả vòng lặp giữa lẫn vòng cuối).
   * **Gated Cross-Attention** đọc trực tiếp chuỗi tín hiệu rời rạc FSQ từ tế bào khác.
2. **World Model 2 tầng (Dual World Model):**
   * *Trực giác (Latent JEPA):* Dự đoán trạng thái ẩn tương lai $\hat{z}_{t+1}$ — vừa tạo động cơ tò mò, vừa làm vector truy xuất ký ức.
   * *Tường minh (Sandbox + Lean 4 Kernel):* Thực thi công thức ngoại suy OOD và chứng minh tactic Lean 4.
3. **Ngôn ngữ Đa bào Tự Tiến hóa (FSQ Bus) + Bộ Biên Dịch sang Tiếng Anh:**
   * Kênh rời rạc FSQ gồm 64 ký hiệu nội bộ, không bao giờ collapse.
   * `CellularLanguageTranslator` tự học từ điển `cellular_dictionary.json` và biên dịch thông điệp FSQ sang câu tiếng Anh đọc hiểu được.
4. **Tận dụng `<THINK>` để nuôi dưỡng cả cụm tế bào (Shared Hippocampus — mới ở v0.3):**
   * **Chia sẻ ngang lúc suy luận (`<MEM>`):** Mọi chuỗi `<THINK>` đã PASS Sandbox/Lean 4 được lưu vào **Shared Hippocampus**; tế bào hàng xóm gặp bài tương tự sẽ kéo ngay kinh nghiệm `<THINK>` qua độ tương đồng JEPA + FSQ.
   * **Tự phản tư 2 lượt (2-Pass Self-Reflection):** Nếu Lượt 1 sai, hệ thống đóng gói `<ERR>đáp án cũ | lỗi Sandbox</ERR>` nạp ngược cho tế bào hàng xóm (hoặc vòng lặp sâu hơn) tự sửa sai ngay lập tức.
   * **Sleep STaR Replay (Chuyển gen ngang lúc ngủ):** Cuối mỗi kỷ nguyên, phát lại các chuỗi `<THINK>` đã kiểm chứng đúng cho toàn bộ cụm tế bào để nâng trí tuệ tập thể mà **tốn 0 tham số thêm**.
5. **Tiến hóa tế bào có cân bằng tải (Switch-MoE Load-Balancing):**
   * **Mitosis (Phân bào kế thừa + Zero-Init Gate)** → **Darwinian Tournament** → **Apoptosis** ở trần 10 tế bào, kèm phạt cân bằng tải để không tế bào nào bị bỏ đói gradient.
6. **Vũ trụ Khoa học 5 Kỷ nguyên Tham số hóa:**
   * `Math` (hàm số tham số hóa) → `Proof` (12 định lý Mini-Mathlib / Lean 4 kèm đồ thị cây mục tiêu) → `Physics` (động lực học 3 khung hình RGB) → `Biology` (lưới tế bào / Turing / thú săn–con mồi) → `CS` (thuật toán rời rạc).
