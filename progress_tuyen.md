# Tiến độ công việc — Tuyến (Core Agentic RAG)

- **Phạm vi phụ trách:** Core Agentic RAG, tối ưu Embedding pipeline, Benchmark & đánh giá end-to-end.
- **Nhánh làm việc:** `origin/AgenticRag` (dựng trên nền `origin/main` @ `3a55ec9`).
- **Cập nhật gần nhất:** 2026-12-09.

---

## 1. Tổng quan hạng mục (mới nhất trước)

| Hạng mục | Phạm vi chính | Trạng thái | Cập nhật |
| :--- | :--- | :---: | :---: |
| **Calculator Lớp 1 + 2** | Mở rộng `calculator.py` (gán biến `;`/`,`, chuỗi bit có dấu cách) + Selective Calculation Gate `needs_calculation()` | Đã hoàn tất & test 4/4 câu tính toán | 2026-12-09 |
| **Tài liệu & Push `origin/AgenticRag`** | Đẩy code end-to-end + 3 tài liệu thiết kế/báo cáo lên `origin/AgenticRag` (`127b6d1`, `48fabb6`, `809fe21`) | Đã push lên remote | 2026-12-09 |
| **Benchmark Chặng 2 (Vòng 1 → 3)** | Đánh giá QA end-to-end trên 40 câu `development` (Qwen 4B + Judge `mistral-large-2512` chuẩn MCQ) | Hoàn tất (**92.75%** tổng · **98.08%** thuần text) | 2026-12-09 |
| **Sao lưu dữ liệu Docker** | Snapshot sạch 4 Docker volume (`qdrant`, `neo4j`, `redis`, `ingestion-artifacts`, ~31.9 MB) + script restore 1-click | Hoàn tất (portable) | 2026-12-09 |
| **Benchmark Chặng 1 (Retrieval)** | Sweep 4 cấu hình (`hybrid`/`dense`/`sparse`, `k=8/10`) trên 200 câu | Hoàn tất (chốt `hybrid k=8/n=30`) | 2026-12-09 |
| **Core Agentic RAG & Benchmark Telemetry** | Tạo `packages/modules/agentic_rag/`, bỏ single-pass RAG cũ, expand `ordinal ±2`, tool `calculate`, thêm `answer_ms`/`llm_calls`/`branch` | Hoàn tất & verified trên Docker | 2026-12-09 |
| **Tối ưu Embedding Pipeline** | Nhận diện linh hoạt Harrier local/alias + retry từng batch với exponential backoff | Hoàn tất (59/59 tests pass) | 2026-12-08 |
| **Thiết kế kiến trúc Core RAG** | Chốt kiến trúc `Decision` (`max_steps=2`), diagram chi tiết & 2 System Prompts súc tích | Hoàn tất (`docs/core-rag-design.md`) | 2026-12-08 |

---

## 2. Chi tiết kết quả & kiểm chứng

### 2.1 Kiến trúc & Code đã tích hợp (`origin/AgenticRag`)
- **Commits trên remote (`origin/AgenticRag`):**
  - `127b6d1` — `pipeline agentic rag end to end v1`
  - `48fabb6` — `change bench and optimize embedding`
  - `809fe21` — `docs: add core-rag-design architecture document`
- **Module mới [`packages/modules/agentic_rag/`](packages/modules/agentic_rag/):**
  - Luồng `Decision` tối đa 2 bước (`answer`, `search_again`, `expand`, `calculate`) + `FinalAnswer` (có 1 lần tự sửa nếu sai JSON / `evidence_ids`).
  - Expand theo `ordinal ∈ [k-2, k+2]` bằng 1 query Qdrant (đã thêm payload index `ordinal` và `by_ordinal_range()`).
  - Context gửi LLM tối giản còn 6 trường sạch (`id`, `heading`, `pages`, `type`, `title`, `text`) với ngân sách `24,000` ký tự và dedup.
  - Tool **`calculate`** dùng Python AST safe evaluator (không dùng `eval()`), hỗ trợ toán học, `log2/log10`, `bin/hex/to_hex/from_bin`, chuỗi bit có dấu cách, và biểu thức nhiều bước gán biến cục bộ.
  - **Selective Calculation Gate (`needs_calculation`)**: chỉ ép đi qua `calculate` khi câu hỏi rõ ràng đòi tính toán/đổi hệ cơ số — đã kiểm tra khớp **4/4 câu `calculation`** và **0/36 câu thường** (0% ảnh hưởng câu thường).
- **Tối ưu Embedding:**
  - `packages/embedding_contract.py`: thêm `is_harrier_model()` & `is_harrier_06b()` để không bị bỏ sót `HARRIER_QUERY_PREFIX` khi chạy model local/alias.
  - `packages/modules/ingestion/services/indexing/embedding_batcher.py`: retry từng batch khi lỗi mạng tạm thời (`Timeout`, `408/429/5xx`, backoff trần `10s`), fail-fast với lỗi cố định (`400/401/422`).
- **Nâng cấp Benchmark:**
  - Lưu & tổng hợp `agentic` (`branch`, `llm_calls`, `followups`), `answer_latency_ms`, `slowest_cases`, `groups.branch` (kèm `mean_answer_ms` riêng cho từng nhánh); xuất thêm cột `answer_ms`, `llm_calls`, `agentic_branch` trong CSV và hiển thị trên UI.
  - Cập nhật `capture.retrieved_passages = list(context.passages.values())` trong `agentic_rag/service.py` sau `search_again`/`expand` để Benchmark chấm `Evidence Recall@k` theo đúng tập chunk cuối cùng đưa cho LLM thay vì chỉ lượt 1.
  - Đổi LLM Judge sang **`mistral-large-2512`** (non-thinking) với rubric **`grounded-qa-grader-v2-concise`** (phù hợp mục tiêu thi MCQ).

### 2.2 Kết quả kiểm thử & Benchmark thực tế
- **Unit tests:**
  - Embedding suite: **59/59 passed**.
  - Agentic RAG + Benchmark + Chat suite (sau Lớp 1 + 2): **75 passed** (riêng `tests/agentic_rag/`: **32/32 passed**).
- **Dữ liệu đã index trên Docker stack (`ai4life`):**
  - `Mang-truyen-thong-cong-nghiep.chunks.json`: **1.035 chunks**, Qdrant `document_chunks` (green, có index `ordinal`), Neo4j (1.036 nodes / 2.069 edges), `state: ready`.
- **Benchmark Chặng 1 — Retrieval (200 câu, 0 lỗi):**
  - Chốt cấu hình mặc định **`hybrid (top_k=8, top_n=30)`**: `Evidence Recall@8 = 93.86%`, `Hit@8 = 98.50%`, `MRR@8 = 75.17%`, `Page Hit@8 = 100%`, `p50 = 1.32s`.
- **Benchmark Chặng 2 — QA End-to-End (40 câu `development`, `Qwen/Qwen3.5-4B` non-thinking + Judge `mistral-large-2512`):**
  - **Vòng 3 (`4795de9d` — 40/40 hoàn tất, 0 lỗi):**
    - `Correctness` tổng: **92.75%** (**31/40** đạt `1.0` · **36/40** đạt `≥ 0.8` · **37/40** đạt `≥ 0.75`).
    - `Correctness` thuần text (`needs_image = false`, 26 câu): **98.08%** (`Faithfulness = 98.73%`).
    - `Faithfulness` tổng: **96.43%** · `Evidence Recall@8`: **98.77%** · `Page Hit@8`: **100%**.
    - `Correct Abstention`: **100% (2/2)** · `False Abstention`: **0% (0/38)**.
    - Fast-path `1-call`: **32/40 câu (80%)** đạt **95.16%** (`p50 = 3.17s`); nhóm rewrite `search_again` (**6 câu**) đạt **87.50%** (cứu Recall lên 100% ở `C042`, `D047`).
    - Thời gian trả lời 38 câu ấm: `p50 = 3.24s`, `mean = 3.47s`, `max = 6.49s` (`llm_calls` TB `1.30`).
- **Tài liệu đã xuất cho team:**
  - [docs/core-rag-design.md](docs/core-rag-design.md) — Kiến trúc Core Agentic RAG, diagram & System Prompts.
  - [docs/benchmark-stage2-round3-team-report.md](docs/benchmark-stage2-round3-team-report.md) — Báo cáo đầy đủ Benchmark Chặng 2 Vòng 3.
  - [docs/change bench and optimize embedding.md](docs/change%20bench%20and%20optimize%20embedding.md) — Tóm tắt thay đổi Benchmark & tối ưu Embedding so với `main`.

---

## 3. Việc còn lại (Next Steps)

- [ ] **Chặng 3 — Benchmark khách quan trên tập `holdout` (160 câu):** chạy đối chứng A/B giữa `Agentic RAG (agent_enabled=true)` vs `Single-pass (agent_enabled=false)` trên 160 câu chưa từng tinh chỉnh.
- [ ] **Xử lý 2 câu tính toán khó gắn bảng/hình (`C039`, `C041`) nếu cần:** cân nhắc bật **Lớp 3 (Selective Thinking)** chỉ cho các câu khớp `needs_calculation()` hoặc thử nghiệm với model trả lời lớn hơn (8B/9B+) khi deploy local.
- [ ] **Đồng bộ thay đổi Lớp 1 + 2 & `progress_tuyen.md` lên `origin/AgenticRag`** và mở PR review merge vào `main`.
- [ ] *(Tùy chọn)* Kiểm thử khôi phục gói backup Docker (`ai4life-data-backup`, 31.9 MB) trên máy triển khai đích bằng `restore-data.ps1` / `restore-data.sh`.
