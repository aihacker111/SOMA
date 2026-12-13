# SOMA v2.0 — Tầm Nhìn & Triết Lý Artificial Life

> **Từ 1 tế bào gốc ~1.73M tham số tự phân bào tiến hóa thành quần thể tối đa 5 tế bào chuyên hóa (4.70M ≤ 5M tham số) — đọc trực tiếp raw UTF-8 không dùng BPE, nhớ ngữ cảnh vô hạn qua Gated DeltaNet + Episodic Spores, tranh luận tập thể bằng chữ tượng hình tự vẽ, và lớn lên nhờ động cơ tò mò Learning Progress + Empowerment.**

---

## 1. Ba trục vượt giới hạn token trong ngân sách ≤ 5M tham số

1. **Trục Đầu vào — Tokenizer-Free (Raw UTF-8 + H-Net):** Không đóng băng bảng từ điển BPE. Sinh vật nhìn trực tiếp 256 byte UTF-8 + 24 thẻ sinh học, rồi tự học điểm ngắt ngữ nghĩa nhân quả (~4 byte/chunk) bằng H-Net. Không bao giờ có `<UNK>`, xử lý mượt mọi ngôn ngữ, số học và mã nguồn.
2. **Trục Ngữ cảnh — Bộ nhớ 3 tầng Vô hạn:**
   * *Tier-1 Working Memory:* FlashAttention cục bộ sắc nét cho cú pháp và tính toán chính xác.
   * *Tier-2 Fast-Weight Stream:* Exact Chunkwise **Gated DeltaNet** với `decay_gene` đột biến theo từng tế bào (thang thời gian nhanh → trung bình → dài → siêu dài), xử lý chuỗi dài tùy ý với VRAM $O(1)$.
   * *Tier-3 Episodic Spores:* Các "bào tử ký ức" tiềm ẩn (`0` tham số trainable) chỉ nảy mầm khi cả **Learning Progress (`arXiv:1703.01732`)** và **Memory Empowerment** cùng vượt ngưỡng.
3. **Trục Ngôn ngữ Nội bộ — PQ Visual Self-Reading Script:**
   * Bảng bộ thủ Product-Quantized ở điểm ngọt `8^4 = 4,096` ký tự tượng hình lõi tự vẽ bằng nét bút thần kinh, ghép thành câu độ dài mở không giới hạn.
   * Bộ thủ chỉ phân bào (*Radical Mitosis*) khi có **nhu cầu giao tiếp thực sự** (người nghe/Mắt bị nhầm + các bộ thủ cũ đã bão hòa), tránh loãng bảng chữ cái.

---

## 2. Quần thể Đa bào & Tiến hóa Trung thực

* **Colony Global Workspace:** Hai tế bào chuyên gia suy nghĩ độc lập ở Vòng 1 (với `cell_persona` riêng + phạt giữ đa dạng hốc sinh thái), trao đổi chữ tự vẽ ở giữa vòng lặp, phản biện chéo ở Vòng 2 và bầu chọn từng token theo độ tự tin (*Confidence Quorum*).
* **Tiến hóa Darwin không gian lận:**
  * Giải đấu phân bào (*Tournament*) chấm trên batch validation riêng biệt chưa thấy.
  * Tự phẫu thuật (*Meta-Surgeon*) chỉ giữ thay đổi khi **thắng nhánh đối chứng chỉ adapt không phẫu thuật** (*adapt-only control arm*) trên bộ validation lớn hơn và giữ vững Empowerment.
  * Chỉ giữ bảo vệ LR chậm vĩnh viễn cho tế bào gốc Cell 0; các tế bào mẹ thế hệ sau tự hết bảo vệ sau `250` bước để quần thể không bị đóng băng tốc độ học.
  * Mọi đánh giá Sandbox và Benchmark đều tắt rò rỉ ROM/Hippocampus, tách sạch tập Valid/Test (MBPP, MiniF2F) và không thưởng giả cho chứng minh Olympiad khi chưa có trình biên dịch Lean 4 thật.
