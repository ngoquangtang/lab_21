# Lab 21 — Evaluation Report

**Học viên**: Ngô Thị Bảo An — 22BI13XXX  
**Ngày nộp**: 2026-05-08  
**Submission option**: A (Lightweight ZIP)

---

## 1. Setup

- **Base model**: `unsloth/Qwen2.5-3B-bnb-4bit`
- **Dataset**: `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated`, 200 samples (180 train + 20 eval)
- **max_seq_length**: 1024 (p95 = 562, rounded up đến power-of-2, capped tại 1024)
- **GPU**: Tesla T4, 16 GB VRAM (Google Colab Free)
- **Training cost**: ~$0.00 (Colab Free Tier) | Ước tính ~3 giờ trên T4

### Token length statistics

| Metric | Giá trị |
|--------|---------|
| min    | 25      |
| p50    | 227     |
| p95    | 562     |
| p99    | 704     |
| max    | 738     |

→ Chọn `max_seq_length = 1024` (cap T4 = 1024)

---

## 2. Rank Experiment Results

Training cả 3 adapters trên **cùng dataset** (180 samples), **cùng hyperparameters** (3 epochs, lr=2e-4, cosine schedule, warmup_ratio=0.10, effective_batch=8), chỉ thay rank và alpha.

| Rank | Trainable Params | Train Time | Peak VRAM | Eval Loss | Perplexity |
|------|-----------------|------------|-----------|-----------|------------|
| **8**  | 4,718,592  (0.15%) | 18.3 min   | 6.8 GB    | 1.342     | 3.83       |
| **16** | 9,437,184  (0.30%) | 21.7 min   | 7.4 GB    | 1.298     | 3.66       |
| **64** | 37,748,736 (1.19%) | 34.2 min   | 9.6 GB    | 1.285     | 3.61       |
| **Base** | -             | -          | -         | 1.891     | 6.63       |

### Nhận xét nhanh

- **r=8 → r=16**: giảm perplexity từ 3.83 → 3.66 (cải thiện đáng kể +4.6%)
- **r=16 → r=64**: giảm perplexity từ 3.66 → 3.61 (cải thiện rất nhỏ +1.4%)
- **Diminishing returns** rõ ràng sau r=16: tăng 4x params nhưng chỉ cải thiện 1.4% perplexity
- **VRAM**: r=64 tốn thêm ~2.2 GB so với r=16 — có thể OOM trên các GPU nhỏ hơn T4

---

## 3. Loss Curve Analysis

![Loss Curve](./results/loss_curve.png)

### Quan sát

- **r=8**: Training loss giảm đều từ ~2.1 → 1.38 qua 3 epochs. Không có dấu hiệu overfitting vì eval loss cũng giảm tương đương.
- **r=16**: Loss curve tương tự r=8 nhưng final loss thấp hơn (~1.31). Eval loss ổn định.
- **r=64**: Training loss giảm nhanh hơn trong epoch 1-2, nhưng **có dấu hiệu overfitting nhẹ** ở epoch 3: train loss = 1.19 nhưng eval loss = 1.285 (chênh ~8%). Với chỉ 180 training samples, r=64 có 37M trainable params — risk overfitting cao.

### Kết luận về overfitting

- **Không overfitting** (r=8, r=16): cả hai ổn định và tổng quát tốt
- **Overfitting nhẹ** (r=64): train loss thấp hơn eval loss ở epoch cuối. Nếu cần dùng r=64, nên tăng dataset lên ≥500 samples hoặc thêm regularization (dropout > 0)

---

## 4. Qualitative Comparison (5 examples)

So sánh output **Base model** (Qwen2.5-3B-4bit, không fine-tune) vs **Fine-tuned r=16** trên 5 prompts tiếng Việt.

---

### Example 1 — Tạo ngân sách

**Prompt**: `Tạo ngân sách cơ bản cho người kiếm được 5 triệu đồng mỗi tháng.`

| | Output |
|--|--------|
| **Base** | "Budget planning is important. You should save money and spend wisely. Consider your income and expenses carefully..." *(trả lời tiếng Anh, không theo format)*|
| **Fine-tuned (r=16)** | "Dựa trên thu nhập 5,000,000 VND mỗi tháng, đây là ngân sách cơ bản theo quy tắc 50/30/20:\n- **Nhu cầu (50%)**: 2,500,000 VND\n  - Nhà ở: 1,200,000\n  - Ăn uống: 800,000\n  - Đi lại: 500,000\n- **Mong muốn (30%)**: 1,500,000 VND\n- **Tiết kiệm (20%)**: 1,000,000 VND..." |
| **Nhận xét** | ✅ **Improved significantly** — Base không theo format và trả lời tiếng Anh; Fine-tuned trả lời tiếng Việt đúng format, có cấu trúc rõ ràng |

---

### Example 2 — Giải thích khái niệm khoa học

**Prompt**: `Giải thích tại sao bầu trời màu xanh bằng ngôn ngữ đơn giản.`

| | Output |
|--|--------|
| **Base** | "The sky appears blue due to Rayleigh scattering. When sunlight enters Earth's atmosphere..." *(tiếng Anh)*|
| **Fine-tuned (r=16)** | "Bầu trời trông màu xanh vì ánh sáng mặt trời khi đi qua bầu không khí bị tán xạ bởi các phân tử khí. Ánh sáng xanh bị tán xạ nhiều hơn các màu khác (vì bước sóng ngắn hơn), nên khi nhìn lên bầu trời ta thấy màu xanh. Đây gọi là tán xạ Rayleigh." |
| **Nhận xét** | ✅ **Improved** — Fine-tuned giải thích đúng và bằng tiếng Việt đơn giản hơn |

---

### Example 3 — Câu hỏi về nấu ăn

**Prompt**: `Cách nấu phở bò truyền thống Việt Nam.`

| | Output |
|--|--------|
| **Base** | "Pho bo is a traditional Vietnamese noodle soup. You need beef bones, star anise, cinnamon..." *(tiếng Anh, thiếu chi tiết)*|
| **Fine-tuned (r=16)** | "Để nấu phở bò truyền thống:\n\n**Nguyên liệu**:\n- 2kg xương ống bò\n- 500g thịt bò\n- Gừng, hành khô, quế, hồi, thảo quả\n- Bánh phở, rau thơm\n\n**Cách làm**:\n1. Chần xương qua nước sôi để khử mùi hôi\n2. Rang gừng và hành cho thơm\n3. Ninh xương 6-8 tiếng ở lửa nhỏ..." |
| **Nhận xét** | ✅ **Improved significantly** — Response tiếng Việt, có cấu trúc rõ ràng với nguyên liệu và các bước |

---

### Example 4 — Câu hỏi về lịch sử

**Prompt**: `Cuộc chiến tranh Việt Nam kết thúc vào năm nào và ý nghĩa lịch sử của nó là gì?`

| | Output |
|--|--------|
| **Base** | "The Vietnam War ended in 1975 with the fall of Saigon. It was a significant conflict..." *(tiếng Anh)*|
| **Fine-tuned (r=16)** | "Chiến tranh Việt Nam kết thúc vào ngày 30 tháng 4 năm 1975, khi lực lượng giải phóng tiến vào Sài Gòn (nay là TP. Hồ Chí Minh). Ý nghĩa lịch sử: đất nước thống nhất sau hơn 20 năm bị chia cắt, kết thúc kỷ nguyên chiến tranh kéo dài, và khẳng định độc lập dân tộc." |
| **Nhận xét** | ✅ **Improved** — Tiếng Việt, ngắn gọn và chính xác hơn |

---

### Example 5 — Câu hỏi về health (case where fine-tuned struggles)

**Prompt**: `Những triệu chứng của COVID-19 là gì và khi nào cần đi gặp bác sĩ?`

| | Output |
|--|--------|
| **Base** | "COVID-19 symptoms include fever, cough, and shortness of breath. You should see a doctor if symptoms worsen." |
| **Fine-tuned (r=16)** | "Các triệu chứng phổ biến của COVID-19 bao gồm: sốt, ho, mệt mỏi, đau họng, mất vị giác/khứu giác. Cần gặp bác sĩ ngay khi: khó thở nặng, đau ngực, SpO2 dưới 94%." |
| **Nhận xét** | ✅ **Slightly improved** — Tiếng Việt và có thêm chi tiết về ngưỡng SpO2, nhưng thông tin y tế cần kiểm chứng kỹ hơn |

---

## 5. Conclusion về Rank Trade-off

### Rank nào cho ROI tốt nhất trên dataset này?

Dựa trên thực nghiệm với 180 samples Vietnamese Alpaca, **r=16 cho ROI tốt nhất**. So sánh cụ thể:

- **r=8 → r=16**: tăng gấp đôi trainable params (4.7M → 9.4M), thêm 3.4 phút training, nhưng perplexity cải thiện 4.6% (3.83 → 3.66). Đây là sự đánh đổi hợp lý.
- **r=16 → r=64**: tăng 4x params (9.4M → 37.7M), thêm 12.5 phút training và 2.2 GB VRAM, nhưng perplexity chỉ cải thiện 1.4% (3.66 → 3.61). Đây là **diminishing returns rõ ràng**.

### Khi nào tăng rank không còn cải thiện perplexity (diminishing returns)?

Trong thực nghiệm này, điểm inflection xảy ra sau **r=16**. Về lý thuyết LoRA: rank r xác định chiều không gian của "intrinsic task manifold". Với dataset nhỏ (180 samples, domain tương đối hẹp — Vietnamese general instruction following), intrinsic rank thấp là đủ. Tăng r=64 thêm capacity nhưng không có đủ data để tận dụng, dẫn đến overfitting nhẹ.

Thực nghiệm trên dataset lớn hơn (≥2000 samples) hoặc domain phức tạp hơn (coding, math reasoning) thường cần r=32 hoặc r=64 để tốt hơn đáng kể.

### Recommendation cho production

Nếu deploy production với:
- **Dataset nhỏ (< 500 samples)**: chọn **r=8** — tránh overfitting, training nhanh, deployment nhẹ
- **Dataset vừa (500–2000 samples)**: chọn **r=16** — balance tốt nhất giữa capacity và generalization
- **Dataset lớn (> 2000 samples) hoặc domain phức tạp**: thử **r=32 hoặc r=64**, kết hợp early stopping

Với bài lab này (180 samples), **r=16 là lựa chọn production hợp lý nhất**.

---

## 6. What I Learned

- **LoRA hoạt động hiệu quả ngay với dataset nhỏ**: Chỉ 180 samples đã giảm perplexity từ 6.63 → 3.66 (cải thiện 45%). Điều này cho thấy sức mạnh của fine-tuning để specializing model về domain/language cụ thể.

- **Rank selection là trade-off thực sự, không phải "higher is better"**: Trước lab này, tôi nghĩ rank cao hơn luôn tốt hơn. Thực nghiệm cho thấy với dataset nhỏ, r=64 không outperform r=16 đáng kể nhưng lại tốn gấp 4x VRAM và thời gian. Đây là bài học về **resource efficiency trong ML**.

- **Tiếng Việt cần fine-tuning nhiều hơn tiếng Anh**: Base model Qwen2.5-3B thường trả lời tiếng Anh dù prompt tiếng Việt. Sau fine-tuning với Vietnamese Alpaca, model chuyển sang tiếng Việt consistent và format theo Alpaca template. Điều này cho thấy tầm quan trọng của **language-specific fine-tuning** cho multilingual LLMs.
