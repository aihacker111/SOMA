# SOMA v6 — Ý Tưởng & Triết Lý: Vỏ Não Liên Kết Đa Tầng + Sự Sống Nhân Tạo Thực Chất

> **Bắt đầu từ 1 Tế bào Gốc ngôn ngữ (`4.65M` tham số), tiến hóa qua chọn lọc tự nhiên + học tăng cường thành Quần thể 4 tế bào chuyên biệt (`4.98M ≤ 5M` tham số), vận hành trên giải phẫu Đồi thị (`256`) + 8 Cột Vỏ Não × 64 nơ-ron (`d_model = 512`, `head_dim = 64`) kết nối bằng sợi liên hợp Monarch 50/50 (`0` tham số thêm), hợp nhất 3 tầng Associative Memory ($O(d)$ Sensory DeltaNet $\to O(e^{512})$ 3L FoX + KV-LSR2 $\to$ Song song SwiGLU + Tổ hợp $512^8$) trên cửa sổ ngữ cảnh dài 1,024+ token với KV-Cache chính xác.**

---

## 1. Tại sao SOMA v6 thay đổi hoàn toàn tư duy thiết kế?

Ở một mô hình siêu nhỏ ($\le 5\text{M}$ tham số), hai thách thức lớn nhất là:
1. **Căng thẳng giữa Ghi nhớ (Memorization) và Khái quát hóa (Generalization):** Dung lượng lưu trữ của mạng nơ-ron nhỏ là hữu hạn. Nếu chỉ dựa vào ma trận tĩnh, mô hình sẽ hoặc học vẹt vụn vặt hoặc quên sạch ngữ cảnh dài.
2. **Chi phí $O(T^2)$ của Transformer & Sự rời rạc khi ghép mảnh:** Khi nâng ngữ cảnh từ `512` lên `1,024+` token và lặp lại qua nhiều vòng suy nghĩ (`4..6 loops`), nếu mọi tầng đều dùng Full Softmax Attention (kèm Prelude/Coda Attention và Selective Dense Mask), chi phí bùng nổ gấp 4× và chậm nặng khi suy luận.

**SOMA v6** giải quyết cả hai bài toán bằng **một nguyên lý duy nhất — Lý thuyết Bộ nhớ Liên kết (Associative Memory Theory)** kết hợp với **Sự sống Nhân tạo thực chất (Functional Artificial Life)**. Không có một mảnh vá rời rạc nào bị ghép thêm; mọi thành phần đều là một tầng của cùng một hệ thống ký ức sống.

---

## 2. Giải phẫu Đồi thị + 8 Cột Vỏ Não & Ba Tầng Ký Ức Liên Kết Thống Nhất

Thay vì nối đặc $d \times d$ tốn kém (khiến mô hình 5M bị bó ở `d_model = 256, head_dim = 32`), SOMA v6 áp dụng đúng giải phẫu vỏ não mới (*Neocortex*):

* **Đồi thị Giác quan (*Thalamus*, `208 ↔ 512`):** `LanguageAdapter` mã hóa từ vựng `3,072` vào không gian gọn `208`, rồi phóng xạ lên `8` Cột Vỏ Não (`512` chiều) và hội tụ ngược về Đồi thị trước khi đọc ra xác suất.
* **8 Cột Vỏ Não × 64 nơ-ron + Bó sợi trục chất trắng (`CorticalColumnLinear` & `CorticalColumnSwiGLU`):**
  $$y = \underbrace{\text{BlockDiag}_8(x; W_{\text{col}})}_{\text{kết nối nội cột } 8 \times 64 \times 64} \;+\; \underbrace{U (V^\top x)}_{\text{bó sợi trục liên cột rank } r}$$
  Giảm $4\times$ tham số tĩnh (ngang `256×256` nhưng vẫn **full-rank `512`** và tối ưu mượt bậc 1 bằng **3D Column Muon**), đồng thời nhân **gấp 4× bộ nhớ động miễn phí** (`+0` tham số) và quy toàn bộ não về chung 1 hệ tọa độ `8 Cột × 64 nơ-ron`.

```
Tokens (3,072) ─► Thalamus (208→512) ─► Sensory Memory (512d) ─► 8-Column Associative Cortex (3L × loops) ─► MotorBlock ─► Thalamus (512→208) ─► Logits
                                          (Tầng 1 + 2)              L0: 8-Col DeltaNet + ColSwiGLU(2560)  (O(T))
                                                                    L1: 8-Col FoX(8Q/2KV) + Parallel SwiGLU / MH-GDAM (O(e^512) + 512^8)
                                                                    L2: 8-Col DeltaNet + ColSwiGLU(2560)  (O(T) + Niche 8×128)
```

### Tầng 1 — Bộ nhớ làm việc tuyến tính $O(d)$ (`GatedDeltaFastWeights`, `32,768` phần tử động)
* Xuất hiện ở cả **Sensory Memory** (nhớ xuyên cửa sổ hội thoại) và hai tầng ngoài **L0, L2** của Vỏ não (nhớ trạng thái biến số trong cửa sổ).
* Với `8 cột × 64d`, ma trận trạng thái động đạt **`8 × 64 × 64 = 32,768` phần tử** (gấp **4×** bản `d=256` mà không vượt trần 5M!), cập nhật bằng **luật Delta đa thang thời gian** (`half-life 8..1024` token) kết hợp tích chập nhân quả 3-tap:
  $$W_t = \alpha_t W_{t-1} + \beta_t (v_t - \alpha_t W_{t-1} k_t) k_t^\top$$
* Tính **chính xác** ở độ phức tạp **$O(T)$** khi huấn luyện (khối WY Schur-complement) và **$O(1)$** khi sinh từng token.

### Tầng 2 — Bộ nhớ phi tham số dung lượng hàm mũ $O(e^d)$ (`Forgetting Attention` + `512d KV Episodic LSR2`)
* **Trong cửa sổ (`L1` — tầng Attention duy nhất toàn mô hình):** **Forgetting Attention (FoX, ICLR 2025)** với **`8 cột × head_dim = 64`** (chuẩn vàng LLM, chống loãng chú ý khi nâng `1,024 → 2,048` token), cổng quên phân tách $g_i - g_j$ chống nhiễu xa và hỗ trợ **KV-Cache chính xác $O(t)$**.
* **Ngoài cửa sổ (`EpisodicLSRMemory`):** Nén từng mảnh **16 token** thành cặp `(Key, Value)` độc lập trong **không gian `512` chiều** ($O(e^{512})$ gần như trực giao tuyệt đối) lưu tại ngân hàng FIFO ngoài ngân sách 5M (`256` slot $\approx 4,096$ token, mở rộng được lên `1,024+` slot lúc chat với `+0` tham số). Truy hồi bằng hàm nhân **Epanechnikov LSR2** có miền hỗ trợ compact.

### Tầng 3 — Bộ nhớ khái quát hóa tổ hợp (`8-Column MHGatedDAMFFN` + Nhiệt độ Biểu sinh $\beta_k$)
* Nằm ngay sau FoX ở tầng giữa `L1`: **Monarch ColSwiGLU (`2,560`) chạy song song với 8 cột Dense Associative Memory có cổng** (mỗi cột `512` nguyên mẫu `64d` $\Rightarrow$ **`4,096` nguyên mẫu thực**), pha trộn **LSE** (khái quát hóa trơn) và **Epanechnikov LSR2** (truy xuất sắc bén không nhiễu), kết hợp trọn sức mạnh LM của SwiGLU với suy luận/chống nhiễu + hàm năng lượng `-E_k` của DenseAM.
* 8 cột hoạt động đồng thời tạo ra **$512^8 \approx 4.7 \times 10^{21}$ trạng thái tổ hợp** — cùng với ổ DenseAM riêng **`8 × 96 = 768` nguyên mẫu/tế bào con** ở L2 và thấu kính Q/V riêng trên cả 3 tầng FoX.

---

## 3. Sự Sống Nhân Tạo Thực Chất (Functional Artificial Life)

Trong SOMA v6, Artificial Life không phải trang trí hình thức mà đóng vai trò trực tiếp vào hiệu năng và khả năng tiến hóa:

1. **Phân nhánh Hình thái Vòng lặp Muộn (*Late-Loop Morphogenetic Branching*):**
   * Ở các vòng lặp sớm (`loop 0 .. T - branch_loops - 1`), **Tế bào Gốc đơn (`K=1`)** chạy một mình (`1×` compute) để xây dựng hiểu biết nền tảng chung.
   * Chỉ ở **`branch_loops = 2` vòng lặp cuối**, Tế bào Gốc mới tách nhánh thành quần thể `K = 4` tế bào chuyên biệt, trao đổi tín hiệu qua **Phản ứng–Khuếch tán Điện sinh học (Bioelectric Reaction-Diffusion)**, mang thấu kính Q/V riêng (`rank=24` ở tầng FoX) và ổ DenseAM cột riêng (`8 × 128 = 1,024` nguyên mẫu ở L2), rồi bỏ phiếu bằng đồng thuận năng lượng tự do.
   * Giảm ~40% chi phí tính toán khi `K=4` mà vẫn giữ trọn khả năng **Tự chữa lành (Self-Healing)** khi một tế bào bị tổn thương.
2. **5 Gen Biểu sinh Điều tiết Trực tiếp Chế độ Ký ức (`+0` tham số ma trận):**
   Mỗi tế bào $k$ mang 5 gen biểu sinh `[lens_gain, niche_gain, diff_gain, dam_temp_shift, ep_gain]`:
   * `dam_temp_shift` ($\Delta \beta_k$) điều chỉnh **nhiệt độ nghịch đảo $\beta_k$** của MHGatedDAMFFN: tế bào có $\beta_k$ cao trở thành chuyên gia **ghi nhớ / toán chính xác** (truy xuất sắc nét); tế bào có $\beta_k$ thấp trở thành chuyên gia **khái quát hóa / hội thoại uyển chuyển** (pha trộn trơn nhiều nguyên mẫu).
   * `ep_gain` điều chỉnh độ nhạy truy hồi ký ức dài hạn từ ngân hàng Episodic LSR2.
3. **Kinh tế Năng lượng ATP Thực từ Học Tăng Cường & Chọn lọc Tự nhiên Darwin:**
   * Năng lượng `ATP` của tế bào không còn dựa trên tỷ lệ bỏ phiếu thuần túy mà được tính từ **đóng góp nhân quả vào phần thưởng RL (`metabolize_rl`)**: tế bào nào bỏ phiếu mạnh cho các nhánh suy luận **đúng** (`advantage > 0`) được thưởng ATP; tế bào đẩy mô hình vào nhánh **sai** (`advantage < 0`) bị trừ ATP.
   * **Phân bào Đấu trường GradMax (*Tournament Mitosis*):** Khi quần thể lớn từ `K=1 → K=4`, nhiều tế bào con đột biến mang DNA trực giao được đấu trường chọn lọc dựa trên cả fitness tức thời lẫn độ nhạy gradient GradMax, vẫn bảo toàn tuyệt đối bất biến đầu ra lúc mới sinh (`newborn invariance < 1e-5`).
   * **Chết rụng Darwin (*Apoptosis & Rebirth*):** Trong cửa sổ chọn lọc tự nhiên (`45%..80%`), cân bằng bias nhân tạo được tắt hoàn toàn. Bất kỳ tế bào con nào bị đói (tỷ lệ dùng thấp *hoặc* ATP tụt do gây hại cho RL) sẽ tự chết rụng và tái sinh từ tế bào cho có ATP cao nhất.

---

## 4. Quy trình Huấn luyện Sống 2 Giai đoạn (Thay thế SFT Phức tạp)

Thay vì 3 giai đoạn rời rạc dễ làm mô hình nhỏ học vẹt văn mẫu SFT trước khi suy luận, SOMA v6 chuyển sang quy trình **2 Giai đoạn Sống**:

1. **Giai đoạn 1 — Phôi thai & In vết Khởi đầu (`pretrain`, `K=1`):**
   * Huấn luyện Tế bào Gốc đơn trên văn bản dài (`1,024` token) với `50%` batch mang ngữ cảnh cửa sổ trước qua `encode_memory` (có gradient xuyên cửa sổ).
   * Kết thúc bằng bước **Cold-Start Imprinting** ngắn (`--imprint-steps`, vẫn `K=1`) chỉ đủ để phôi thai biết định dạng thẻ `<USER>/<ASSISTANT>/<THINK>` và vượt ngưỡng `pass@4 > 0` (tránh tình trạng RL không có tín hiệu phần thưởng ban đầu).
2. **Giai đoạn 2 Thống nhất — RL + Chọn lọc Tự nhiên (`evolve-rl`, `K=1 → K=4`):**
   * Đóng băng bản sao Tế bào Gốc `K=1` làm **mỏ neo KL vĩnh viễn** (`1×` compute, tương thích toán học tuyệt đối khi mô hình lớn từ `K=1 → K=4` nhờ bất biến sơ sinh).
   * Chạy **Online GRPO** trên các tác vụ có đáp án đúng tuyệt đối (Toán học, Theo dõi biến, Logic, Đọc hiểu `<CTX>`, và **Truy hồi Ký ức Xuyên cửa sổ** có gradient truyền thẳng qua DeltaNet + Episodic LSR2), xen kẽ với **Offline Preference RL (DPO)** để tinh luyện sự tự nhiên, tinh tế khi trò chuyện.
   * Song hành là **Mitosis** ($K=1 \to 4$), **RL-ATP Metabolism**, và **Darwinian Apoptosis**: trong $N$ con đường chuyên hóa khả dĩ, chọn lọc tự nhiên kết hợp áp lực phần thưởng RL sẽ tự chọn ra cấu trúc quần thể mạnh nhất thay vì ép khuôn bằng SFT.
