# Báo cáo Thay đổi: Benchmark & Tối ưu Embedding (so với `origin/main`)

**Nền so sánh:** `origin/main` (`3a55ec9`) → nhánh `feat/agentic-rag-deep-dive`

---

## Phần 1 — Những thay đổi trong module Benchmark (10 file)

Mục tiêu: nối luồng Benchmark sang **Agentic RAG**, đo chi tiết **thời gian trả lời từng câu + số lượt gọi LLM + nhánh thực thi**, và tinh chỉnh **LLM Judge** phù hợp bài toán MCQ ngắn gọn.

### 1. Ghi nhận & tổng hợp Telemetry Agentic + thời gian trả lời riêng
- **Lưu thông tin Agentic cho từng câu (`domain.py`, `case_runner.py`, `store.py`):**
  - Thêm trường `agentic` (`branch`, `llm_calls`, `followup_status`, `followups`) vào `CaseResult` và bản tóm tắt lưu trong Redis (`store.py`).
- **Bổ sung thống kê tổng hợp (`metrics.py`):**
  - `answer_latency_ms` (`min`, `mean`, `p50`, `p95`, `max`): tách riêng thời gian trả lời thực tế của RAG khỏi thời gian chấm Judge (`total_ms`).
  - `llm_calls` (`total`, `mean`, `distribution`): biết chính xác bao nhiêu câu chạy `1`, `2`, `3` lượt LLM.
  - `groups.branch`: tổng hợp điểm và thời gian riêng theo từng nhánh (`direct_answer`, `calculate`, `search_again`, `expand`...).
  - `slowest_cases`: liệt kê Top 10 câu trả lời chậm nhất kèm nhánh và số lượt LLM.
- **Cập nhật Export CSV & UI (`export.py`, `frontend/assets/benchmark-view.mjs`):**
  - Thêm 3 cột vào file CSV xuất ra: `answer_ms`, `llm_calls`, `agentic_branch`.
  - Hiển thị trực tiếp `branch`, số lượt `llm_calls` và `answer_ms` trong chi tiết từng câu trên giao diện Benchmark.

### 2. Nối version prompt & tinh chỉnh LLM Judge
- **Ghi nhận đúng version prompt Agentic (`service.py`, `tasks.py`):**
  - Đổi `chat_prompt_version` từ `CHAT_PROMPT_VERSION` cũ sang `AGENTIC_PROMPT_VERSION` (`agentic-rag-v4`) để manifest benchmark phản ánh đúng pipeline mới.
- **Tắt thinking cho Judge khi dùng chung model Qwen (`config.py`):**
  - Trong `json_judge_config()`, truyền `enable_thinking=False` nếu Judge dùng chung model mặc định có bật `LLM_DISABLE_THINKING=true`; giữ `enable_thinking=None` khi dùng model Judge độc lập (như `mistral-large-2512`) để không gửi field lạ sang provider khác.
- **Cập nhật rubric chấm chuẩn MCQ (`grading.py`):**
  - Nâng `GRADER_PROMPT_VERSION` từ `grounded-qa-grader-v1` → **`grounded-qa-grader-v2-concise`**.
  - Chấm `correctness` theo việc trả lời **đúng và đủ các vế câu hỏi đặt ra** (đủ chọn đúng đáp án MCQ), không trừ điểm vì bỏ qua giải thích/ví dụ phụ không được hỏi, vẫn phạt chặt mọi sai số liệu/đơn vị hoặc thiếu vế chính.

---

## Phần 2 — Hai phần tối ưu trong code Embedding (3 file)

*(Tóm tắt từ `docs/embedding-optimization.md`, đã vượt qua 59/59 unit tests)*

### 1. Nhận diện linh hoạt model Harrier theo token tên/đường dẫn (`packages/embedding_contract.py`)
- **Lỗi trước khi sửa:** Code so sánh cứng `model == "microsoft/harrier-oss-v1-0.6b"`. Khi chạy local với đường dẫn thư mục (`/models/harrier-0.6b`, `D:\models\harrier-oss-v1-0.6b`) hoặc alias vLLM/Ollama, phép so sánh trả về `False` → **âm thầm không gắn `HARRIER_QUERY_PREFIX`** lúc truy vấn, làm tụt chất lượng search mà không báo lỗi.
- **Cách đã sửa:**
  - Tách 2 hàm kiểm tra theo ranh giới token (không phân biệt hoa thường): `is_harrier_model(model)` (nhận mọi biến thể Harrier) và `is_harrier_06b(model)` (nhận riêng bản 0.6B).
  - `query_input()` gắn `HARRIER_QUERY_PREFIX` cho mọi model khớp `is_harrier_model()` và chống gắn lặp (idempotent).
  - `validate_dimensions()` kiểm tra đúng `1024` chiều khi `is_harrier_06b()` đúng (tránh lỗi nếu sau này dùng bản Harrier kích thước khác).

### 2. Retry theo từng batch với Exponential Backoff khi lỗi mạng thoáng qua (`config.py`, `embedding_batcher.py`)
- **Lỗi trước khi sửa:** Khi ingest ~1.035 chunk, `encode_many()` gửi nhiều HTTP batch nối tiếp mà **không có retry ở mức batch**. Nếu request thứ 200 gặp lỗi mạng thoáng qua (`Timeout`, `429`, `502`/`503`), toàn bộ job fail và Celery phải embed lại từ batch 1.
- **Cách đã sửa:**
  - Thêm 2 biến cấu hình trong `packages/modules/ingestion/core/config.py`: `INDEXING_EMBEDDING_MAX_RETRIES` (mặc định `3`) và `INDEXING_EMBEDDING_RETRY_BACKOFF_SECONDS` (mặc định `1.0`).
  - Trong `embedding_batcher.py`, chỉ retry **đúng batch bị lỗi** với thời gian chờ tăng dần `backoff * 2^(attempt - 1)` (trần `10s`), giữ nguyên toàn bộ vector các batch trước đó.
  - Phân loại lỗi chặt: **chỉ retry lỗi tạm thời** (`httpx.RequestError`, `ConnectionError`, `TimeoutError`, HTTP `408`/`429`/`5xx`); **fail-fast ngay** với lỗi cố định (`400`/`401`/`403`/`404`/`422`, `ValueError`), kèm log `retry_count`.
