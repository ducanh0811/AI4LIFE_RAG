# Báo cáo Đánh giá Hệ thống Agentic RAG — Bộ Benchmark MCQ 200 câu

- **Ngày đánh giá:** 2026-12-09
- **Bộ đề:** `docs/Benchmark-Mang-truyen-thong-cong-nghiep-MCQ.json` (200 câu trắc nghiệm 4 lựa chọn A/B/C/D từ tài liệu *Mạng truyền thông công nghiệp*)
- **Dữ liệu kết quả:** `docs/benchmark-mcq-200-v5-no-thinking-results.json`
- **Cấu hình hệ thống:**
  - **Model suy luận:** `Qwen/Qwen3.5-4B` (`enable_thinking=False`, JSON mode)
  - **Embedding & Retrieval:** `Harrier-OSS-v1-0.6B`, Hybrid Search (Qdrant Dense + BM25) + mở rộng ngữ cảnh liền kề qua Neo4j (`NEXT`), `top_k = 8`
  - **Kiến trúc MCQ 1 bước:** Tách riêng `question` cho bước Retrieval (không truyền 4 phương án vào tìm kiếm để tránh nhiễu), sau đó đưa đầy đủ `evidence + question + options` vào bước Generation để đối chiếu trực tiếp và chọn đáp án.
  - **Công cụ hỗ trợ:** AST safe calculator (hỗ trợ toán học, chuyển đổi hệ cơ số và `crc_mod2` chia đa thức modulo-2) kèm Selective Calculation Gate.

---

## 1. Kết quả tổng quan

| Chỉ số | Kết quả |
|---|---:|
| **Tổng số câu chạy / Hoàn thành** | **200 / 200** (0 lỗi hệ thống, 1 câu không chốt được chữ cái) |
| **Độ chính xác tổng (MCQ Accuracy)** | **90.00%** (`180 / 200`) |
| **Độ chính xác câu thuần văn bản (`needs_image = false`, 125 câu)** | **93.60%** (`117 / 125`) |
| **Độ chính xác câu cần đọc hình/sơ đồ (`needs_image = true`, 75 câu)** | **84.00%** (`63 / 75`) |
| **Latency `p50` (Median)** | **2.59 giây** |
| **Latency `p95` (Tail)** | **7.19 giây** |
| **Latency trung bình (`mean`)** | **3.51 giây** |
| **Latency tối đa (sau warm-up GPU)** | **9.86 giây** |

> **Lưu ý về thời gian khởi động:** 3 câu đầu tiên (`A001`–`A003`) mất ~31.8s do GPU trên Modal ở trạng thái cold-start; trên toàn bộ 197 câu sau khi ấm máy, không có câu nào vượt quá 9.86 giây.

---

## 2. Phân tích chi tiết

### 2.1. Theo độ khó (`difficulty`)

| Độ khó | Đúng / Tổng | Accuracy |
|---|---:|---:|
| `easy` | 60 / 60 | **100.00%** |
| `medium` | 74 / 80 | **92.50%** |
| `hard` | 46 / 60 | **76.67%** |

### 2.2. Theo loại câu hỏi (`type`)

| Loại câu hỏi | Đúng / Tổng | Accuracy |
|---|---:|---:|
| `fact` | 59 / 59 | **100.00%** |
| `definition` | 14 / 14 | **100.00%** |
| `unanswerable` | 8 / 8 | **100.00%** |
| `figure` | 30 / 34 | **88.24%** |
| `comparison` | 21 / 24 | **87.50%** |
| `multi-hop` | 24 / 28 | **85.71%** |
| `table` | 11 / 13 | **84.62%** |
| `calculation` | 13 / 20 | **65.00%** |

### 2.3. Theo số hop (`hops`)

| Số hop | Đúng / Tổng | Accuracy |
|---|---:|---:|
| 1 hop | 124 / 129 | **96.12%** |
| 2 hops | 45 / 59 | **76.27%** |
| 3 hops | 10 / 11 | **90.91%** |
| 4 hops | 1 / 1 | **100.00%** |

### 2.4. Theo số lượt gọi LLM & nhánh Agentic

| Nhóm vận hành | Đúng / Tổng | Tỷ lệ |
|---|---:|---:|
| **1 lượt gọi LLM** (87.0% số câu) | 160 / 174 | **91.95%** |
| **2 lượt gọi LLM** (5.0% số câu) | 9 / 10 | **90.00%** |
| **3 lượt gọi LLM** (7.5% số câu) | 10 / 15 | **66.67%** |
| **4 lượt gọi LLM** (0.5% số câu) | 1 / 1 | **100.00%** |
| Nhánh `direct_answer` | 164 / 178 | **92.13%** |
| Nhánh `calculate` | 9 / 12 | **75.00%** |
| Nhánh `calculate+calculate` | 1 / 1 | **100.00%** |
| Nhánh `calculate+search_again` | 0 / 1 | 0.00% |
| Nhánh `search_again` | 4 / 4 | **100.00%** |
| Nhánh `search_again+search_again` | 2 / 3 | **66.67%** |
| Nhánh `expand` | 0 / 1 | 0.00% |

---

## 3. Đánh giá điểm mạnh

1. **Độ chính xác cao và ổn định trên toàn bộ 200 câu (`90.00%`):**
   - Đạt tuyệt đối **100%** ở 4 nhóm quan trọng: `easy` (`60/60`), `fact` (`59/59`), `definition` (`14/14`) và `unanswerable` (`8/8`).
   - Không bị ảo giác kiến thức ngoài ở các câu hỏi không có trong tài liệu (`unanswerable = 100%`).
2. **Tốc độ đáp ứng nhanh, độ trễ đuôi kiểm soát chặt:**
   - **87%** số câu hoàn thành chỉ trong **1 lượt gọi LLM** với `p50 = 2.59s`.
   - `p95 = 7.19s` và mức cao nhất sau warm-up dưới `10s`, phù hợp để triển khai thực tế và thi đấu thời gian thực.
3. **Năng lực đọc hiểu văn bản và tổng hợp đa hop tốt:**
   - Nhóm thuần văn bản đạt **93.60%** (`117/125`); câu `1 hop` đạt **96.12%**, câu `3–4 hops` đạt **91.67%** (`11/12`).
   - Công cụ tính toán tích hợp xử lý tốt các bài tính phức tạp như chia đa thức CRC (`B037`) và khung Modbus (`C048`).

---

## 4. Phân tích điểm yếu (20 câu sai — 10.00%)

### 4.1. Câu hỏi phụ thuộc hình ảnh / sơ đồ / bảng dạng ảnh — **12 / 20 câu sai (60%)**
- `figure` (4 câu): `A039`, `A043`, `A046`, `B031` — liên quan đến quy ước dạng sóng trên hình, thứ tự nguyên hàm dịch vụ, kiến trúc lớp trên hình và cấu hình cổng quang.
- `multi-hop` có hình (3 câu): `B042`, `B044`, `D027` (`no_choice`).
- `calculation` dựa trên sơ đồ khung (2 câu): `C040` (mã căn cước 11 bit DeviceNet), `C046` (tổng bit khung lỗi CAN gồm cờ lỗi + phân cách lỗi).
- `table` dạng ảnh (2 câu): `B033`, `D033` (Bảng 5.1 PLC IEC 61131-5).
- `comparison` từ sơ đồ chân cắm (1 câu): `B041` (chân cắm DB-9 vs DB-25).

### 4.2. Câu hỏi thuần văn bản — **8 / 20 câu sai (40%)**
- `calculation` thuần text (5 câu): `A036`, `A037`, `B036`, `D026`, `D049` — chủ yếu do model lập sai công thức/hệ số hoặc bỏ qua bước gọi `calculate` khi thấy số gần đúng trong các phương án nhiễu.
- `comparison` (2 câu): `C019`, `C021` — nhầm chi tiết giữa hai phiên bản/khái niệm gần nhau (`DP-V1` vs `DP-V0`, đối tượng tĩnh vs động).
- `multi-hop` (1 câu): `D050` — nhầm vế giao diện được OPC thay thế (`DDE` vs `DPM`).

---

## 5. Khuyến nghị cải thiện

1. **Chuẩn hóa hình ảnh, sơ đồ khung và bảng dạng ảnh lúc Ingestion (ưu tiên số 1):**
   - Dùng VLM chạy offline 1 lần để chuyển các `Hình` / `Bảng` quan trọng sang định dạng có cấu trúc (Markdown table cho bảng mã lệnh/chân cắm/dịch vụ; bảng trường `tên trường | số bit/byte | tổng` cho sơ đồ khung truyền; chuỗi mũi tên thứ tự cho sơ đồ khối/nguyên hàm) rồi index lại.
   - Giải quyết trực tiếp **60% số câu sai hiện tại** mà không làm tăng latency lúc vận hành.
2. **Nâng độ chính xác nhóm `calculation` (`65.00%`):**
   - Tăng cường hướng dẫn trích xuất đủ tham số từ `evidence` trước khi lập công thức và đảm bảo mọi phép tính thời gian lan truyền, overhead, xác suất lỗi đều đi qua công cụ `calculate`.

---

## 6. Hướng dẫn chạy lại Benchmark MCQ 200 câu

### Điều kiện tiên quyết
1. Khởi động stack Docker và đảm bảo dữ liệu sách đã được index sẵn (Qdrant + Neo4j + Redis):
   ```bash
   docker compose up -d
   curl http://127.0.0.1:8020/health/ready
   ```
   *(Lưu ý: cổng API mặc định theo `.env` là `8020` hoặc `8000`; chỉnh lại `--api-url` nếu cổng của bạn khác.)*
2. Đảm bảo máy có Python 3.11+ đã cài `httpx` (hoặc chạy bằng `uv run python`).

### Lệnh chạy
- **Chạy toàn bộ 200 câu MCQ** (3 luồng song song, tự lưu checkpoint mỗi 20 câu và in bảng tổng hợp cuối):
  ```bash
  python scripts/run_mcq_benchmark.py
  ```
- **Chạy nhanh vài câu mẫu để kiểm tra trước** (ví dụ `A001` và `B037`):
  ```bash
  python scripts/run_mcq_benchmark.py --case-ids A001,B037 --no-resume
  ```
- **Tùy chỉnh cổng API, số luồng hoặc file xuất kết quả:**
  ```bash
  python scripts/run_mcq_benchmark.py \
    --api-url http://127.0.0.1:8000/v1/chat/agentic \
    --dataset docs/Benchmark-Mang-truyen-thong-cong-nghiep-MCQ.json \
    --output docs/benchmark-mcq-200-results.local.json \
    --top-k 8 \
    --workers 3
  ```

### Cách hoạt động của script
- Mỗi câu hỏi được gửi tới `POST /v1/chat/agentic` với payload `{"message": question, "options": options, "top_k": 8}`.
- Backend Agentic RAG **chỉ dùng `question` để truy xuất (Retrieval)** nhằm tránh 3 đáp án nhiễu làm lệch tìm kiếm, sau đó đưa đủ `evidence + question + options` vào bước Generation để chọn đáp án (`selected_option`).
- Script chấm nhị phân (`1` nếu `selected_option == correct_option`, ngược lại `0`) và thống kê `Accuracy`, `p50/p95/mean` latency theo độ khó, loại câu hỏi và `needs_image`.

