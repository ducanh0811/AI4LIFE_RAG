# Báo cáo Thay đổi: Benchmark & Tối ưu Embedding (so với `origin/main`)

**Nền so sánh:** `origin/main` (`3a55ec9`) → nhánh `origin/AgenticRag`

---

## Phần 1 — Toàn bộ thay đổi liên quan đến Benchmark (13 file)

Mục tiêu: nối Benchmark sang **Agentic RAG**, đo chi tiết **thời gian trả lời từng câu + số lượt gọi LLM + nhánh thực thi**, đảm bảo Retrieval chấm đúng context sau `search_again`/`expand`, và tinh chỉnh **LLM Judge** phù hợp bài toán thi MCQ.

### 1. Ghi nhận & tổng hợp Telemetry Agentic + thời gian trả lời riêng
- **Lưu dữ liệu Agentic theo từng case** (`benchmark/domain.py`, `benchmark/case_runner.py`, `benchmark/store.py`):
  - Thêm trường `agentic` (`branch`, `llm_calls`, `followup_status`, `followups`) vào `CaseResult` và bản tóm tắt lưu trong Redis (`store.py`) để API tổng hợp được ngay mà không cần đọc lại file JSON từng case.
- **Cập nhật `capture.retrieved_passages` sau vòng Agentic** (`agentic_rag/service.py`):
  - Ghi lại danh sách chunk cuối cùng (`context.passages.values()`) vào `capture.retrieved_passages` sau khi `search_again` / `expand` hoàn tất để `RetrievalScorer` phản ánh đúng `Evidence Recall@k` thực tế đưa cho LLM.
- **Bổ sung thống kê tổng hợp (`benchmark/metrics.py`):**
  - `answer_latency_ms` (`min`, `mean`, `p50`, `p95`, `max`): tách riêng độ trễ trả lời của RAG khỏi thời gian chấm Judge (`total_ms`).
  - `llm_calls` (`total`, `mean`, `distribution`): thống kê tổng lượt gọi LLM, trung bình/câu và phân bố `1 / 2 / 3` lượt.
  - `groups.branch`: tổng hợp điểm **và `mean_answer_ms`** riêng cho từng nhánh (`direct_answer`, `calculate`, `search_again`, `expand`...).
  - `slowest_cases`: liệt kê Top 10 câu trả lời chậm nhất kèm `type`, `difficulty`, `answer_ms`, `total_ms`, `llm_calls`, `branch`.

### 2. Cập nhật Export CSV, Frontend UI & Test
- **Export CSV (`benchmark/export.py`):** bổ sung 3 cột mới `answer_ms`, `llm_calls`, `agentic_branch`.
- **Frontend UI & Test (`frontend/assets/benchmark-view.mjs`, `tests/test_frontend.py`):** hiển thị `branch`, số lượt `llm_calls`, `answer_ms` và đối tượng `agentic` ngay trong màn hình chi tiết từng case trên UI, kèm cập nhật unit test frontend.

### 3. Nối pipeline, cấu hình thinking & nâng cấp LLM Judge
- **Nối version prompt & pipeline mới (`benchmark/service.py`, `benchmark/tasks.py`, `packages/main.py`):**
  - Đổi `chat_prompt_version` từ `CHAT_PROMPT_VERSION` cũ sang `AGENTIC_PROMPT_VERSION` (`agentic-rag-v4`) để manifest benchmark khớp pipeline thực thi.
  - Nối `app.state.chat` sang `AgenticChatService` (bật `json_mode=True` cho `HttpChatModel`).
- **Tắt thinking có điều kiện (`compose.yaml`, `packages/config.py`, `chat/model.py`, `benchmark/config.py`):**
  - Thêm biến `LLM_DISABLE_THINKING` (mặc định `false`).
  - Trong `BenchmarkSettings.json_judge_config()`, chỉ truyền `enable_thinking=False` khi Judge dùng chung model Qwen mặc định; giữ `enable_thinking=None` khi cấu hình Judge độc lập (như `mistral-large-2512`) để không gửi tham số lạ sang provider khác.
- **Nâng cấp rubric Judge chuẩn MCQ (`benchmark/grading.py`):**
  - Đổi `GRADER_PROMPT_VERSION` từ `grounded-qa-grader-v1` → **`grounded-qa-grader-v2-concise`**.
  - Chấm `correctness` theo việc trả lời **đúng và đủ mọi vế câu hỏi đặt ra** (đủ chọn đúng đáp án MCQ), không phạt thiếu giải thích/ví dụ phụ không được hỏi, vẫn phạt chặt sai số/đơn vị/thiếu vế chính.
  - Siết hướng dẫn schema `facts` (`0..len(key_facts)-1`, bắt buộc có `evidence_indices` hợp lệ khi `supported`) giúp giảm lỗi `StructuredOutputError` ở Judge xuống `0/40`.

### 4. Chi tiết các trường Benchmark: Thêm mới & Trùng tên nhưng khác cách tính

#### 4.1 Các trường MỚI HOÀN TOÀN so với `origin/main`

| Vị trí | Trường | Kiểu & nội dung |
| :--- | :--- | :--- |
| **`case`** | `agentic` | `branch` (vd `direct_answer`, `search_again+calculate`), `llm_calls` (1–3), `followup_status`, `followups[]` (danh sách bước `search_again`/`expand`/`calculate` kèm `query`/`expression`/`result`/`status`) |
| **`summary`** | `answer_latency_ms` | `min`, `mean`, `p50`, `p95`, `max`, `sample_count` (thời gian trả lời RAG thuần, tách khỏi Judge) |
| **`summary`** | `llm_calls` | `total`, `mean`, `distribution` (phân bố số câu chạy 1 / 2 / 3 lượt) |
| **`summary`** | `slowest_cases[]` | Top 10 câu có `answer_ms` cao nhất (`case_id`, `type`, `difficulty`, `answer_ms`, `total_ms`, `llm_calls`, `branch`) |
| **`summary.groups`** | `groups.branch.<name>` | `count`, `mean_answer_ms`, `metrics` theo từng nhánh Agentic |
| **CSV export** | 3 cột mới | `answer_ms`, `llm_calls`, `agentic_branch` *(nâng tổng cột CSV từ 18 → 21 cột)* |

#### 4.2 Các trường TRÙNG TÊN với `origin/main` nhưng KHÁC CÁCH TÍNH / KHÁC Ý NGHĨA

| Trường | Trên `origin/main` | Trên nhánh Agentic RAG (Stage 2 Vòng 3) |
| :--- | :--- | :--- |
| **`case.passages`** & **`metrics.retrieval.*`** (`evidence_recall_at_k`, `evidence_hit_at_k`, `mrr_at_k`, `page_hit_at_k`) | Chấm cố định trên đúng **top-`k` (8 chunk)** của 1 lượt retrieval duy nhất. | Sau `search_again` / `expand`, `capture.retrieved_passages` được cập nhật thành **toàn bộ chunk cuối trong `context`** (`[E1 cũ] + [8 mới] + [E2..E8 cũ]`, có thể 13–16 chunk).<br>→ `Recall/Hit/PageHit` đo **độ phủ cuối cùng của Agentic**.<br>→ `mrr_at_k` có thể `< 1/8` (vd `A037` có `mrr = 1/13 = 0.0769` dù `k = 8`) vì 8 chunk mới được chèn lên trước `E2..E8` cũ. |
| **`metrics.qa.correctness`** & **`grading.correctness`** | Rubric `grounded-qa-grader-v1`: chấm phủ toàn bộ `gold_answer` & mọi `key_facts` (kể cả ví dụ/giải thích phụ). | Rubric **`grounded-qa-grader-v2-concise`**: chấm **đúng & đủ mọi vế câu hỏi đặt ra (chuẩn MCQ)**, không phạt thiếu giải thích/ví dụ phụ, vẫn phạt chặt sai số/đơn vị/thiếu vế chính. |
| **`metrics.qa.citation_reference_validity`** | Single-pass chèn `[1]`, `[2]` vào giữa text nên regex `\[(\d+)\]` chấm ra tỷ lệ `> 0`. | Agentic RAG trả chuỗi `answer` sạch và tách trích dẫn ra trường JSON `citations` (`evidence_ids`) → không có `[1]` trong text nên chỉ số này luôn trả `0.0` (không phải lỗi mất citation). |
| **`case.timings.answer_ms`** & **`case.timings.steps`** | Chỉ gồm 1 bước `retrieval` + 1 bước `llm`. | Gồm **tổng thời gian toàn vòng Agentic** (1–3 bước `llm` + các bước `retrieval` bổ sung / `expand` / `calculate`). |
| **`case.usage`** & **`summary.usage`** | 1 lượt LLM trả lời + 1 lượt Judge. | Tổng token của **tất cả các lượt LLM trong vòng Agentic (1–3 lượt)** + token Judge (`mistral-large-2512`). |
| **`case.citations[]`** | Citations sinh từ single-pass context. | Chỉ chứa các chunk model chọn trong `evidence_ids`, gồm `index`, `chunk_id`, `source_uri`, `pages`. |
| **`manifest.chat_prompt_version`** / **`judge_prompt_version`** / **`judge_model`** | Prompt chat cũ / `grounded-qa-grader-v1` / dùng chung model trả lời. | `agentic-rag-v4` / `grounded-qa-grader-v2-concise` / `mistral-large-2512` (độc lập với `Qwen/Qwen3.5-4B`). |

---

## Phần 2 — Hai tối ưu + cấu hình batch trong code Embedding (4 file)

*(Chi tiết kiểm thử 59/59 test pass: `test_harrier.py`, `test_embedding_batcher.py`, `test_config.py`, `test_bundle_builder.py`)*

### 1. Nhận diện linh hoạt model Harrier theo token tên/đường dẫn (`packages/embedding_contract.py`)
- **Lỗi trước khi sửa:** Code so sánh cứng `model == "microsoft/harrier-oss-v1-0.6b"`. Khi chạy local với đường dẫn thư mục (`/models/harrier-0.6b`, `D:\models\harrier-oss-v1-0.6b`) hoặc alias vLLM/Ollama, phép so sánh trả `False` → **âm thầm không gắn `HARRIER_QUERY_PREFIX`** lúc truy vấn, làm tụt chất lượng tìm kiếm mà không báo lỗi.
- **Cách đã sửa:**
  - Tách 2 hàm kiểm tra theo ranh giới token (không phân biệt hoa thường): `is_harrier_model(model)` và `is_harrier_06b(model)`.
  - `query_input()` gắn `HARRIER_QUERY_PREFIX` cho mọi model khớp `is_harrier_model()` và chống gắn lặp (idempotent).
  - `validate_dimensions()` kiểm tra đúng `1024` chiều khi `is_harrier_06b()` đúng (tránh từ chối nhầm nếu sau này dùng bản Harrier kích thước khác).

### 2. Retry theo từng batch với Exponential Backoff + mở cấu hình batch GPU (`ingestion/core/config.py`, `embedding_batcher.py`, `compose.yaml`)
- **Lỗi trước khi sửa:**
  - `encode_many()` gửi nhiều HTTP batch nối tiếp mà **không có retry ở mức batch**: nếu batch thứ 200 gặp lỗi mạng thoáng qua (`Timeout`, `429`, `502`/`503`), cả job fail và Celery phải embed lại từ batch 1.
  - `compose.yaml` fix cứng `INDEXING_EMBEDDING_BATCH_SIZE="4"` và `MAX_PAYLOAD_TOKENS="2000"`, không override được qua `.env` khi chạy trên GPU.
- **Cách đã sửa:**
  - Thêm 2 biến cấu hình (`ingestion/core/config.py`): `INDEXING_EMBEDDING_MAX_RETRIES` (mặc định `3`) và `INDEXING_EMBEDDING_RETRY_BACKOFF_SECONDS` (mặc định `1.0`).
  - Trong `embedding_batcher.py`, chỉ retry **đúng batch lỗi** với exponential backoff `backoff * 2^(attempt - 1)` (trần `10s`), giữ nguyên vector các batch đã xong.
  - Phân loại lỗi chặt: **chỉ retry lỗi tạm thời** (`httpx.RequestError`, `ConnectionError`, `TimeoutError`, HTTP `408`/`429`/`5xx`); **fail-fast ngay** với lỗi cố định (`400`/`401`/`403`/`404`/`422`, `ValueError`), kèm log `retry_count`.
  - Trong `compose.yaml`: mở cấu hình qua biến môi trường với mặc định tối ưu GPU `INDEXING_EMBEDDING_BATCH_SIZE=${INDEXING_EMBEDDING_BATCH_SIZE:-16}` và `INDEXING_EMBEDDING_MAX_PAYLOAD_TOKENS=${INDEXING_EMBEDDING_MAX_PAYLOAD_TOKENS:-8000}`.
