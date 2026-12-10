# Báo Cáo So Sánh Chi Tiết 3 Phiên Bản Dữ Liệu Ingestion (`v0` vs `v1` vs `v2`) trên Bộ Benchmark 500 Câu MCQ

**Ngày thực hiện:** 2026-12-10  
**Bộ test chuẩn:** [Benchmark-Mang-truyen-thong-cong-nghiep-MCQ-500.json](file:///d:/AI4Industry/artifacts/main-latest/docs/Benchmark-Mang-truyen-thong-cong-nghiep-MCQ-500.json) (500 câu hỏi, phân bố 20% `easy` / 40% `medium` / 40% `hard`, 8 loại câu hỏi, đáp án cân bằng tuyệt đối `A=125, B=125, C=125, D=125`, phủ 174 trang từ trang 16–271)  
**Điều kiện kiểm soát (Apples-to-Apples):** Cả 3 phiên bản dữ liệu được đánh giá trên **cùng 1 kiến trúc Agentic RAG v4** (`top_k=7`, `top_n=30`, `search_again → widen 8`, Post-Answer Mental-Math Verification Gate + Few-shot, không thinking mode, `workers=3`, API `http://127.0.0.1:8020/v1/chat/agentic`).

---

## 1. Mô tả 3 phiên bản dữ liệu được so sánh

| Phiên bản | Commit Git | File nguồn & số chunk | Đặc điểm chính | File kết quả raw |
|---|---|---|---|---|
| **Data v0** | `28d5660` | `Mang-truyen-thong-cong-nghiep.chunks.json` (**1,035 chunks**) | Chunk nhỏ gọn theo đoạn ngữ nghĩa từ bản Markdown gốc; giữ nguyên văn bản & mô tả hình gốc. | [benchmark-mcq-500-v0-1035chunks.json](file:///d:/AI4Industry/artifacts/main-latest/docs/benchmark-mcq-500-v0-1035chunks.json) |
| **Data v1** | `4226982` | `Data-AI4I-Hackathon-subsections.chunks.json` (**411 chunks**, `hash 4c526b95...`) | Gom 1 chunk / tiểu mục (`subsection`), mô tả ảnh viết lại ngắn gọn (TB ~310 ký tự/hình), `max_input_tokens=2400`. | [benchmark-mcq-500-ragv4-data-v1.json](file:///d:/AI4Industry/artifacts/main-latest/docs/benchmark-mcq-500-ragv4-data-v1.json) |
| **Data v2** | `c1a83e3` | `Data-AI4I-Hackathon-subsections.chunks.json` (**411 chunks**, `hash f4f4e029...`) | Cùng cấu trúc 411 tiểu mục nhưng nhồi thêm **+1,417 dòng** (175 mô tả ảnh dài TB 1,141 ký tự + 43 block `Mô tả ngữ nghĩa bảng`), chunk dài nhất lên tới `2,578 tokens`, nâng `max_input_tokens=3200`. | [benchmark-mcq-500-ragv4-data-v2.json](file:///d:/AI4Industry/artifacts/main-latest/docs/benchmark-mcq-500-ragv4-data-v2.json) |

---

## 2. Tổng quan hiệu năng: Accuracy, Latency & Retrieval

| Chỉ số | **Data v0** (`1,035` chunks) | **Data v1** (`411` chunks cũ) | **Data v2** (`411` chunks mới) | Ghi chú |
|---|---:|---:|---:|---|
| **Hoàn thành / Lỗi HTTP** | `500 / 0` | `500 / 0` | `500 / 0` | Ổn định 100% |
| **No-choice (từ chối trả lời)** | `6` | `5` | `5` | 0 lỗi format chữ cái |
| **Tổng Accuracy** | **455 / 500 (91.00%)** | 445 / 500 (**89.00%**) | 432 / 500 (86.40%) | **v0 dẫn đầu (+2.0% vs v1, +4.6% vs v2)** |
| **Latency `p50`** | **2,287 ms** | 2,633 ms | 2,759 ms | v0 nhanh hơn v2 ~0.47s |
| **Latency `p90`** | **4,309 ms** | 4,522 ms | 5,471 ms | v2 chậm vọt ở đuôi trên |
| **Latency `p95`** | **5,181 ms** | 5,881 ms | 6,813 ms | **v0 nhanh hơn v2 1.63s** |
| **Latency `mean`** | **2,773 ms** | 3,412 ms | 3,800 ms | **v0 nhanh hơn v2 1.03s** |
| **Retrieval Page Hit Rate** (`n=469`) | 96.16% | **97.01%** | **97.01%** | Cả 3 đều >96% |
| **Retrieval Page Recall** (`n=469`) | 93.82% | 95.74% | **95.95%** | v1 & v2 nhỉnh hơn ~2% |
| **Retrieval MRR** (`n=469`) | 88.13% | **90.76%** | 89.87% | **v1 xếp hạng đầu tốt nhất** |

---

## 3. Phân tích chi tiết theo Độ khó, Số Hop & Ảnh/Text

### 3.1. Theo Độ khó & Ảnh/Text

| Nhóm | Số câu | **Data v0** | **Data v1** | **Data v2** | Chênh lệch (v0 vs v1 / v1 vs v2) |
|---|---:|---:|---:|---:|---|
| `easy` | 100 | **97.00%** (97) | **97.00%** (97) | 94.00% (94) | `0.00%` / **+3.00%** |
| `medium` | 200 | **95.00%** (190) | 93.00% (186) | 92.00% (184) | **+2.00%** / +1.00% |
| **`hard`** | 200 | **84.00%** (168) | 81.00% (162) | 77.00% (154) | **+3.00%** / **+4.00%** |
| **`needs_image = False` (Text)** | 435 | **90.11%** (392) | **90.11%** (392) | 87.36% (380) | **Hòa tuyệt đối** / **+2.75%** |
| **`needs_image = True` (Ảnh)** | 65 | **96.92%** (63) | 81.54% (53) | 80.00% (52) | **+15.38%** / +1.54% |

### 3.2. Theo Số Hop suy luận (Accuracy + Retrieval)

| Số Hop | Số câu | **Data v0** (Acc / Ret Hit / MRR) | **Data v1** (Acc / Ret Hit / MRR) | **Data v2** (Acc / Ret Hit / MRR) |
|---|---:|---|---|---|
| `1-hop` | 125 | `96.00%` (120) · `93.68%` · `87.46%` | **`96.80%`** (121) · `97.89%` · `93.46%` | `94.40%` (118) · `97.89%` · `92.40%` |
| `2-hop` | 267 | **`92.51%`** (247) · `96.63%` · `88.93%` | `91.01%` (243) · `95.88%` · `90.43%` | `89.89%` (240) · `95.88%` · `89.94%` |
| **`3-hop`** | 108 | **`81.48%`** (88) · `97.20%` · `86.73%` | `75.00%` (81) · `99.07%` · `89.17%` | `68.52%` (74) · `99.07%` · `87.46%` |

> **Nhận xét quan trọng:** Ở nhóm `3-hop` phức tạp nhất, Retrieval của `v1` và `v2` đạt tới **99.07% Hit**, nhưng Accuracy của `v2` lại rớt xuống **68.52%** (thua `v0` tới **-12.96%** và thua `v1` **-6.48%**). Đây là bằng chứng trực tiếp cho hiện tượng **loãng ngữ cảnh (*Lost in the Middle*)** khi chunk quá dài.

---

## 4. Phân tích theo 8 Loại câu hỏi

| Loại câu hỏi | Tổng | **Data v0** (`1,035`) | **Data v1** (`411` cũ) | **Data v2** (`411` mới) | Retrieval Hit (v0 / v1 / v2) |
|---|---:|---:|---:|---:|---|
| `definition` | 35 | 97.14% (34) | **100.00%** (35) | **100.00%** (35) | `85.71% / 94.29% / 94.29%` |
| `comparison` | 75 | 94.67% (71) | **98.67%** (74) | 96.00% (72) | `97.30% / 100.00% / 100.00%` |
| `fact` | 85 | **97.65%** (83) | 95.29% (81) | 94.12% (80) | `98.82% / 100.00% / 100.00%` |
| `multi-hop` | 85 | **95.29%** (81) | **95.29%** (81) | 89.41% (76) | `100.00% / 100.00% / 100.00%` |
| `unanswerable` | 30 | 93.33% (28) | **96.67%** (29) | **96.67%** (29) | — |
| `figure` | 65 | **96.92%** (63) | 81.54% (53) | 80.00% (52) | `100.00% / 100.00% / 100.00%` |
| `table` | 50 | **82.00%** (41) | 78.00% (39) | 78.00% (39) | `100.00% / 100.00% / 100.00%` |
| `calculation` | 75 | **72.00%** (54) | 70.67% (53) | 65.33% (49) | `86.67% / 84.00% / 84.00%` |

---

## 5. Hành vi Agentic Loop & Giao thoa lỗi (Overlap Analysis)

### 5.1. Số lượt gọi LLM & nhánh hành động

| Chỉ số Agentic | **Data v0** | **Data v1** | **Data v2** |
|---|---:|---:|---:|
| `1 LLM call` | 409 (81.8%) | **417 (83.4%)** | 406 (81.2%) |
| `2 LLM calls` | 74 (14.8%) | 62 (12.4%) | 60 (12.0%) |
| **`3 LLM calls`** | **17 (3.4%)** | 21 (4.2%) | **34 (6.8%)** *(gấp đôi v0)* |
| `search_again + search_again` | 3 | **2** | **10** *(gấp 5 lần v1)* |
| `calculate` tool usage (trên 75 câu toán) | **48/75 (64.0%)** | 46/75 (61.3%) | 44/75 (58.7%) |
| Acc khi gọi `calculate` | **70.8%** (34/48) | 65.2% (30/46) | 70.5% (31/44) |
| Số chunk trung bình trong context | 7.19 | 7.13 | 7.21 |

### 5.2. Phân tích giao thoa (Venn / Head-to-Head)
- **Cả 3 bản cùng đúng:** **399 / 500** (79.8%) · **Cả 3 bản cùng sai:** **15 / 500** (3.0%).
- **Chỉ duy nhất `v0` đúng:** **18 câu** (`figure: 7`, `calculation: 6`, `table: 4`, `multi-hop: 1`).
- **Chỉ duy nhất `v1` đúng:** **12 câu** (`calculation: 6`, `table: 2`, `comparison: 2`, `fact: 1`, `unanswerable: 1`).
- **Chỉ duy nhất `v2` đúng:** **7 câu** (`calculation: 3`, `table: 2`, `multi-hop: 1`, `unanswerable: 1`).
- **Đối đầu trực tiếp `v1` vs `v2`:**
  - `v1` đúng & `v2` sai: **35 câu** (`calculation: 13`, `multi-hop: 6`, `fact: 5`, `figure: 5`, `table: 3`, `comparison: 2`, `unanswerable: 1`).
  - `v2` đúng & `v1` sai: **22 câu** (`calculation: 9`, `fact: 4`, `figure: 4`, `table: 3`, `multi-hop: 1`, `unanswerable: 1`).
  - **Chênh lệch ròng:** `v1` thắng `v2` **+13 câu (+2.60%)**.

---

## 6. Nguyên nhân gốc rễ & Khuyến nghị chốt hệ thống

### 6.1. Vì sao **Data v2 (`c1a83e3`)** lại kém hơn **Data v1 (`4226982`)**?
1. **Phình độ dài chunk làm loãng tín hiệu (Signal-to-Noise giảm mạnh):** Thêm +1,417 dòng mô tả ảnh dài (~1,141 ký tự/hình) và 43 block mô tả bảng vào cùng 411 chunks đẩy độ dài chunk tối đa lên `2,578 tokens`. Khi nạp `top_k=7` vào LLM, prompt dài ra đáng kể khiến:
   - Model tốn gấp đôi số lượt 3-call (`34` vs `17` ở v0) và gấp 5 lần số lượt `search_again+search_again` (`10` vs `2` ở v1).
   - Độ trễ `p95` tăng lên `6.81s` (+0.93s so với v1, +1.63s so với v0).
   - Độ chính xác tụt mạnh nhất ở các câu cần đọc sâu: `3-hop` (`75% → 68.52%`), `hard` (`81% → 77%`), `multi-hop` (`95.29% → 89.41%`), `calculation` (`70.67% → 65.33%`).
2. **Lỗi chèn block mô tả bảng cắt ngang bảng thật:** Ví dụ ở Bảng 4.6 (DeviceNet, dòng 6126–6130 trong `Data-AI4I-Hackathon-subsections.md`), block `> **[Mô tả ngữ nghĩa bảng]**` bị chèn chen ngay trước ô cuối của dòng cuối bảng → dẫn tới cả **`M063`** và **`M064`** (2 câu hỏi trực tiếp Bảng 4.6) đều **đúng trên v1 nhưng sai trên v2**.
3. **Mô tả ảnh dài trong v2 không giúp cải thiện nhóm `figure`:** `figure` thậm chí giảm nhẹ từ `81.54%` (v1) → `80.00%` (v2).

### 6.2. Nên chọn **Data v0 (`1,035` chunks)** hay **Data v1 (`411` chunks cũ)** làm bản chạy chính?

| Tiêu chí quyết định | **Data v0 (`1,035` chunks)** | **Data v1 (`411` chunks cũ)** |
|---|---|---|
| **Tổng Accuracy (500 câu)** | **91.00%** *(cao nhất)* | 89.00% |
| **435 câu Text thuần (công bằng 100%)** | **90.11%** *(hòa)* | **90.11%** *(hòa)* |
| **Tốc độ phản hồi (`p50 / p95`)** | **2.29s / 5.18s** *(nhanh nhất)* | 2.63s / 5.88s |
| **Retrieval Hit / MRR** | 96.16% / 88.13% | **97.01% / 90.76%** *(cao nhất)* |
| **Điểm mạnh riêng** | `figure` (96.92%), `hard` (84%), `3-hop` (81.48%), `table` (82%), `calculation` (72%) | `definition` (100%), `comparison` (98.67%), `unanswerable` (96.67%) |
| **Lưu ý thiên vị dữ liệu** | Bộ 500 câu sinh từ cùng nguồn `.md` gốc nên nhóm `figure` (65 câu) có lợi thế wording | Khác nguồn mô tả hình nên phản ánh sát hơn trường hợp đề thi paraphrase ảnh |

### 6.3. Đề xuất hành động cho team
1. **Không nên dùng Data v2 (`c1a83e3`)** ở trạng thái hiện tại vì vừa **giảm 2.6% Accuracy** vừa **tăng ~1s latency `p95`** so với Data v1.
2. **Nếu ưu tiên hiệu năng thực chiến cao nhất & tốc độ nhanh nhất (`91.00%`, `p50=2.29s`, `p95=5.18s`):** Chọn **Data v0 (`1,035` chunks)** kết hợp **RAG v4**.
3. **Nếu team vẫn muốn giữ kiến trúc chunk theo tiểu mục (`ingestion_v2`):** Quay về **Data v1 (`4226982`, `89.00%`)** thay vì `c1a83e3`, và nếu muốn cải thiện `Data v1` lên ngang/vượt `v0` thì chỉ nên **chia nhỏ các tiểu mục quá dài (>1,200 tokens)** và **bổ sung mô tả ngắn gọn các hình kỹ thuật quan trọng (không viết dài dòng ảnh bìa/con dấu, không chèn vào giữa bảng Markdown)**.
