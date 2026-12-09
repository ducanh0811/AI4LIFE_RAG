# Báo cáo Đánh giá Agentic RAG — Benchmark Chặng 2 (Vòng 3)

**Ngày chạy:** 2026-12-09  
**Run ID:** `4795de9dcd884b11987c790e5fbba0e9`  
**Nhánh / Phiên bản:** `feat/agentic-rag-deep-dive` · `chat_prompt_version = agentic-rag-v4`  
**Dữ liệu đã index:** `Mang-truyen-thong-cong-nghiep.chunks.json` (**1.035 chunks**, job `3a0bfa9d-e851-40f2-ab21-c529be7517b5`)  
**Tập đánh giá:** `Benchmark-Mang-truyen-thong-cong-nghiep.json` → **`partition = "development"` (40 câu phân tầng đều 8 loại, 3 mức khó)**  
**Cấu hình hệ thống:**
- **Retrieval:** Hybrid Search (Dense `microsoft/harrier-oss-v1-0.6b` 1024-dim + Sparse `qdrant/bm25`, `top_n = 30 → top_k = 8`)
- **Agentic Loop:** `max_steps = 2`, 4 hành động (`answer`, `search_again`, `expand` theo `ordinal ±2`, `calculate` bằng Python AST safe evaluator)
- **Model trả lời:** `Qwen/Qwen3.5-4B` (`LLM_DISABLE_THINKING = true`, chạy trên Modal L40S)
- **Model chấm (LLM Judge):** **Mistral Large 3 (`mistral-large-2512`, non-thinking)** theo rubric **`grounded-qa-grader-v2-concise`** *(chấm đúng & đủ mọi vế câu hỏi đặt ra chuẩn MCQ, không phạt thiếu giải thích/ví dụ phụ, vẫn phạt chặt sai số/đơn vị/thiếu vế chính)*.

---

## 1. Tóm tắt kết quả chính (Executive Summary)

| Chỉ số | Kết quả Vòng 3 | Ghi chú |
| :--- | :---: | :--- |
| **Tỷ lệ hoàn tất / Lỗi** | **40 / 40 (0 lỗi)** | 0 lỗi ở Agentic RAG, 0 lỗi ở LLM Judge. |
| **Correctness (tổng 40 câu)** | **92.75%** | **31/40** câu đạt tuyệt đối `1.0` · **36/40 (90%)** đạt `≥ 0.8` · **37/40 (92.5%)** đạt `≥ 0.75`. |
| **Correctness — Thuần text (`needs_image = false`, 26 câu)** | **98.08%** | Faithfulness **98.73%**, Recall@8 **98.48%**. |
| **Correctness — Có hình/sơ đồ (`needs_image = true`, 14 câu)** | **82.86%** | Faithfulness **92.14%**, Recall@8 **100.0%**. |
| **Faithfulness (độ trung thực ngữ cảnh)** | **96.43%** | Rất ít ảo giác (hallucination). |
| **Evidence Recall@8 / Hit@8 / Page Hit@8** | **98.77% / 100% / 100%** | `MRR@8 = 74.98%` (đoạn đúng thường nằm vị trí #1–#2). |
| **Correct Abstention / False Abstention** | **100% (2/2) / 0% (0/38)** | Từ chối đúng 100% câu ngoài tài liệu, không từ chối nhầm câu nào. |
| **Thời gian trả lời (`answer_ms`, 38 câu ấm)** | **p50 = 3.24s · mean = 3.47s · max = 6.49s** | *(Gộp cả 2 câu đầu dính Modal GPU cold-start 21s: `p50 = 3.29s`, `mean = 4.56s`.)* |
| **Số lượt gọi LLM (`llm_calls`)** | **TB = 1.30 lượt/câu** | **32/40 (80%)** chạy 1 lượt · **4/40** chạy 2 lượt · **4/40** chạy 3 lượt. |
| **Tiêu thụ token trả lời (Answer-only)** | **~3,899 tokens/câu** | TB `3,790` prompt tokens + `109` completion tokens (tổng 155,964 tokens / 40 câu). |

---

## 2. Kết quả chi tiết theo phân nhóm

### 2.1 Theo loại câu hỏi (`type`)

| Loại câu | Số câu | Correctness | Faithfulness | Evidence Recall@8 | Đánh giá nhanh |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `fact` | 11 | **100.0%** | **100.0%** | 100.0% | Xuất sắc — 11/11 câu đạt 1.0. |
| `comparison` | 5 | **100.0%** | **100.0%** | 100.0% | Xuất sắc — 5/5 câu đạt 1.0. |
| `table` | 3 | **100.0%** | **100.0%** | N/A | Đã sửa triệt để lỗi đọc nhầm bảng + đổi đơn vị (`C016`: `0.5 → 1.0`). |
| `unanswerable` | 2 | **100.0%** | **100.0%** | N/A | Cả 2 câu đều tự kiểm tra `search_again` trước khi trả chuẩn `NO_INFORMATION`. |
| `definition` | 3 | **93.3%** | **100.0%** | 100.0% | 2/3 đạt 1.0, 1 câu `0.8` (`C006`, đúng cơ chế nhưng thiếu phạm vi áp dụng). |
| `figure` | 7 | **91.4%** | **95.3%** | 100.0% | 4/7 đạt 1.0, 3 câu đạt `0.8` (`A019`, `A028`, `D013`). |
| `multi-hop` | 5 | **87.0%** | **96.0%** | 93.3% | Rewrite (`search_again`) cứu Recall từ 50% → 100% ở `C042`, `D047` và 33% → 67% ở `D050`. |
| `calculation` | 4 | **63.8%** | **77.5%** | 100.0% | Thuần text (`B048`: 1.0, `A037`: 0.9) rất tốt; hụt ở 2 câu bảng bit/hình (`C039`, `C041`). |

### 2.2 Theo độ khó (`difficulty`), yêu cầu hình (`needs_image`) và số bước suy luận (`hops`)

| Nhóm | Số câu | Correctness | Faithfulness | Evidence Recall@8 |
| :--- | :---: | :---: | :---: | :---: |
| `easy` | 14 | **98.57%** | **100.0%** | 100.0% |
| `medium` | 14 | **97.14%** | **97.64%** | 95.24% |
| `hard` | 12 | **80.83%** | **90.83%** | 100.0% |
| `needs_image = false` | 26 | **98.08%** | **98.73%** | 98.48% |
| `needs_image = true` | 14 | **82.86%** | **92.14%** | 100.0% |
| `hops = 1` | 28 | **97.14%** | **98.82%** | 100.0% |
| `hops = 2` | 9 | **83.89%** | **90.00%** | 94.44% |
| `hops = 3` | 3 | **78.33%** | **93.33%** | 100.0% |

---

## 3. Hiệu quả định tuyến Agentic & số lượt gọi LLM

### 3.1 So sánh theo số lượt gọi LLM (`llm_calls`)

| Số lượt LLM | Số câu | Correctness TB | Đạt `1.0` | Đạt `≥ 0.8` | Faithfulness | `answer_ms` (`p50`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1` lượt** (`direct_answer`) | **32 (80%)** | **95.16%** | **27/32 (84.4%)** | **31/32 (96.9%)** | **97.41%** | **3.17s** *(min 1.50s)* |
| **`2` lượt** (`calculate` / `search_again`) | **4 (10%)** | **83.75%** | 2/4 | 2/4 | 95.00% | 5.11s |
| **`3` lượt** (`2 tool + FinalAnswer`) | **4 (10%)** | **82.50%** | 2/4 | 3/4 | 90.00% | 5.55s |

- **Fast-path 1 lượt LLM gánh 80% lượng câu hỏi với độ chính xác 95.16%**: trong 32 câu chỉ sai thật duy nhất **1 câu** (`C039`, `0.25`).
- **Agentic 2–3 lượt kích hoạt đúng nhóm khó (7/8 câu là `hard`, 1 câu `medium` multi-hop)**, cứu trực tiếp nhiều câu mà single-pass trước đây bị điểm 0.0–0.5.

### 3.2 Chi tiết 6 câu sử dụng Rewrite (`search_again`) — Correctness TB **87.50%**, Faithfulness **96.67%**

| Mã câu | Loại / Độ khó | Nhánh | Query rewrite model tự sinh | Recall (trước → sau) | Correctness | `answer_ms` |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| `D050` | `multi-hop` / med | `search_again` | `"INTERBUS phần mềm giao diện lấy dữ liệu quá trình"` | `33.3% → 66.7%` | **1.00** | 6.13s |
| `A049` | `unanswerable` / hard | `search_again × 2` | `"TCP window size limit control mechanism"` ... | N/A | **1.00** | 4.98s |
| `B050` | `unanswerable` / hard | `search_again × 2` | `"bước sóng 850 nm 1300 nm cáp quang đa chế độ"` ... | N/A | **1.00** | 5.21s |
| `A037` | `calculation` / hard | `search_again + calculate` | `"UART 9600 bit/s cấu trúc khung số bit start stop parity"` | `100% → 100%` | **0.90** | 6.49s |
| `C042` | `multi-hop` / hard | `search_again` | `"CAN bus 1 Mbit/s chiều dài tối đa"` | **`50% → 100%`** | **0.75*** | 4.67s |
| `D047` | `multi-hop` / hard | `search_again` | `"HSE hệ thống bus cấp chức năng"` | **`50% → 100%`** | **0.60** | 5.54s |

*\*`C042`: trả lời chính xác cả 3 vế câu hỏi (`PROFIBUS 400 m`, `DeviceNet 100 m`, `CAN 40 m`, `Faithfulness = 100%`); chỉ bị Judge trừ 0.25 do thiếu ý phụ `50 kbit/s ở 1000 m` trong gold.*

### 3.3 Hiệu quả Tool `calculate` (Python AST safe evaluator)
- **`B048` (Nyquist + Shannon — hard):** `calculate("2*3000*log2(2), 3000*log2(1+1000)")` → `[6000, 29901.678777]` → đáp án **`6000 bit/s` và `29901.68 bit/s`** (**Correctness = 1.00**, `3.73s`).
- **`A037` (UART 9600 bit/s — hard):** `calculate("9600//11, 9600//11*8")` → `[872, 6976]` → đáp án **`872 ký tự/s`, `6976 bit/s`** (**Correctness = 0.90**, **Faithfulness = 1.00**, `6.49s`).

---

## 4. Phân tích độ trễ (`answer_ms`)

- **38 câu chạy ở trạng thái ấm:** `p50 = 3.24s`, `mean = 3.47s`, `max = 6.49s` (trong đó `retrieval p50 ≈ 1.02s` do round-trip mạng tới Modal US-East và `llm p50 ≈ 2.49s`).
- **2 ngoại lệ duy nhất (`A002`: `25.54s`, `A015`: `24.91s`):** là 2 câu chạy đầu tiên (`concurrency = 2`), bị **21.1 giây Modal GPU cold-start** ở bước `retrieval` (container embedding khởi động lại sau khi ngủ), không phải độ trễ của pipeline RAG.
- **Chi phí thực của `reason` + Agentic:** so trên cùng 30 câu 1-call ấm với baseline không `reason`, chi phí thêm chỉ đúng **~0.3 giây/câu** (`llm mean: 1.98s → 2.26s`). Khi chạy **local** (embedding + LLM cùng máy), bước `retrieval` dự kiến giảm từ ~1.0s xuống còn **~50–150ms**.

---

## 5. Phân tích 3 lỗi còn tồn tại (`correctness < 0.75`)

Trên toàn bộ 40 câu, chỉ còn **3 câu sai thật** (cả 3 đều thuộc nhóm `hard` và `needs_image = true`):

| Mã câu | Điểm | Nguyên nhân gốc | Hướng khắc phục đề xuất |
| :--- | :---: | :--- | :--- |
| **`C039`** (`calculation`, `hard`) | `0.25` | Model 4B chọn `direct_answer`, **bỏ qua `calculate`**, đồng thời đọc lướt bảng 4.6 (12 cột bit có `\multicolumn`) rồi nhẩm sai sang `0x195` (đúng là `0x3C5`). | Thêm cổng kiểm tra chọn lọc ép gọi `calculate` cho bài đổi `hex`/nhị phân + hỗ trợ `int("0 1 1 1 1 000101", 2)` tự bỏ khoảng trắng + cân nhắc bật `thinking` chọn lọc chỉ cho nhóm bài tính toán/ghép bit. |
| **`C041`** (`calculation`, `hard`) | `0.40` | Model đã tự gọi `calculate` 2 lần, nhưng đưa nhãn chữ vào `expression` (`"LLC: 1+1+...; MAC: ..."`) nên parser báo `invalid syntax`, sau đó fallback tự nhẩm sót HDLC (`10` thay vì `19 byte`). | Mở rộng `calculator.py` hỗ trợ gán biến cục bộ phân tách bằng `;` (`LLC = 1+1+1+5; MAC = ...; Total = LLC + MAC + HDLC`). |
| **`D047`** (`multi-hop`, `hard`) | `0.60` | Đã gọi `search_again` tìm đúng cả INTERBUS và HSE (`Recall = 100%`), nhưng tổng hợp nhầm vị trí nối cấp của INTERBUS (nêu *"nối Chấp hành và Bus quá trình"* thay vì *"Điều khiển và Chấp hành"* theo Hình 1.2). | Cải thiện mô tả chuẩn hóa cấu trúc phân cấp Hình 1.2 trong dữ liệu chunk hoặc dùng model trả lời lớn hơn (8B/9B+) cho các câu tổng hợp sơ đồ đa bước. |

---

## 6. Kết luận & Đề xuất bước tiếp theo cho Team

1. **Retrieval và nền tảng Agentic đã đạt độ chín rất cao:** `Evidence Recall@8 = 98.77%`, `Page Hit@8 = 100%`, `Faithfulness = 96.43%`, `Correctness thuần text = 98.08%`, `Correct Abstention = 100%`, `0` lỗi hệ thống.
2. **Đủ điều kiện chuyển sang Chặng 3 (Đánh giá khách quan trên tập `holdout` 160 câu chưa từng tinh chỉnh):**
   - Khuyến nghị chạy đối chứng **A/B trên `holdout` (160 câu)**: Agentic RAG (`agent_enabled = true`) vs Single-pass (`agent_enabled = false`) với cùng retrieval `hybrid k=8/n=30` và cùng Judge `mistral-large-2512` để chứng minh định lượng mức tăng từ Agentic + `calculate` trên dữ liệu hoàn toàn mới.
3. **Nếu cần nâng thêm nhóm `calculation` phức tạp trước khi chốt bản final:** chỉ cần áp **Lớp 1 (`calculator` hỗ trợ `;` và bỏ khoảng trắng bit)** + **Lớp 2 (Selective Calculation Gate)** — không ảnh hưởng tới 80% câu 1-call đang đạt 95.16%.
