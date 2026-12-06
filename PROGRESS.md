## Neo4j graph tab (2026-12-06)

Stored NEXT/CONTAINS relationships are shown with node and edge properties,
filters, search and bounded pagination. Verification: 258 Python tests passed
(1 skipped), 10 frontend tests passed, Ruff passed. A separate real Neo4j
fixture verified 3 nodes and 3 relationships. The full Markdown book remains
in background embedding; its worker was not restarted.

# Update 2026-12-06: Markdown ingestion and NEXT showcase

Implemented: direct Markdown sources, flat
chunk contracts, NEXT-only expansion, durable inspection artifacts and before/after
showcase. Old multi-tenant/batch fixtures have been migrated to the current
single-file contract. Runtime verification and final test counts are recorded in
docs/superpowers/plans/2026-12-06-ingestion-execution.md. No source Markdown is modified.

# Theo dõi tiến độ theo MR

## Update 2026-12-05: Agentic placeholder and Harrier defaults

- Runtime follow-up: Mistral model/key and real Harrier embeddings verified with
  HTTP 200. Small CPU/RAM limits configured; four infrastructure containers have
  the limits applied. API/worker image export is blocked by Docker storage
  becoming read-only while C: has about 0.17 GiB free. See
  [runtime validation](docs/runtime-validation.md) for exact results and limits.

- Agentic RAG is code-only scaffolding: `/v1/chat/agentic` returns HTTP 501.
  `/v1/chat` continues to use single-pass retrieval and answer generation.
- Removed reranking from the retrieval service, settings, Compose and frontend.
- Follow-up: removed document reorder, its configuration and telemetry stage.
  Retrieval and chat context preserve descending search/RRF score order.
  Follow-up checks: 47 focused Python tests and 4 frontend tests passed; Standards
  and Spec reviews each found 0 issues. Full suite: 203 passed, same 7 failures
  and 2 collection errors. See [review details](docs/remove-reorder-review.md).
- Default embedding/tokenizer: `microsoft/harrier-oss-v1-0.6b`; query-only
  retrieval instruction and 1024-dimensional provider response validation.
- Added a credential-presence helper that returns booleans only. The user's
  `.env` was not modified; its existing values still override defaults.
- Validation: 50 focused Python tests and 4 frontend tests passed; changed-file
  lint and formatting passed. Full suite: 206 passed, 7 ingestion failures,
  2 collection errors, 1 skipped. See [validation details](docs/agentic-rag-validation.md).
- Live provider inference, Docker build and reindexing were not verified.

The section below records the earlier 2026-12-04 baseline.


Cập nhật: 2026-12-04. Bắt đầu theo dõi từ thời điểm này, không tổng hợp lại các công việc cũ. Chi tiết hệ thống nằm trong [ARCHITECTURE.md](ARCHITECTURE.md).

## Quy ước

- Mỗi MR có một mục riêng, ghi ID/link thật khi có.
- MR mới nhất đặt trên cùng, trong cả bảng tổng quan và phần chi tiết.
- Trạng thái: Chưa bắt đầu → Đang làm → Chờ review → Đã merge; ghi rõ blocker nếu bị chặn.
- Ghi phạm vi, checklist, commit kiểm chứng, kết quả test và việc còn lại.
- Chỉ đánh dấu đã merge khi đã xác nhận trên remote.

## Tổng quan — mới nhất trước

Baseline bên dưới là trạng thái hệ thống hiện tại, làm mốc cho các MR tiếp theo; không phải một MR đã tạo trên remote.

| MR | Phạm vi | Trạng thái | Cập nhật |
|---|---|---|---|
| Baseline hiện tại | RAG một file, chat stateless, frontend và monitoring | Có implementation; chưa xác nhận end-to-end trên server | 2026-12-04 |

## Chi tiết MR — mới nhất trước

### Baseline — Hệ thống hiện tại

- **Ngày ghi nhận:** 2026-12-04.
- **Local HEAD:** `1009bd3` — `docs: current architecture validation`.
- **MR/link:** chưa có thông tin xác nhận; mục này ghi nhận hiện trạng, không đánh dấu đã merge.
- **Tài liệu chi tiết:** [ARCHITECTURE.md](ARCHITECTURE.md).

#### Workflow hiện có

| Luồng | Trạng thái hiện tại |
|---|---|
| Document processing | PDF placeholder, endpoint xử lý trả 501 |
| Input | Một file JSON chứa `text`, submit qua `source_uri` local |
| Ingestion | Redis queue → Celery → đọc nguồn → chunking → enrichment → embedding → ghi Qdrant/Neo4j |
| Chunking | Heading-aware Markdown; prose/semantic có điều kiện; splitter code, table, list và fallback |
| Retrieval | Query embedding → Qdrant dense/BM25 + RRF → bỏ hit không có text → rerank → reorder; đã bỏ dedup |
| Chat | Một lượt retrieval, ghép context, một lần gọi LLM; trả answer/citations/performance |
| Frontend | HTML/CSS/JavaScript thuần, chat và dashboard; API serve frontend/assets, hỗ trợ Live Server qua CORS |
| Monitoring | Health, cấu hình, latency từng stage, traces, counts và usage provider nếu có |
| Runtime | Modular monolith FastAPI + Celery worker dùng chung code/image; Compose; worker concurrency 1 |

#### Dữ liệu và contract

| Nơi lưu | Dữ liệu hiện có / giới hạn |
|---|---|
| Filesystem | JSON nguồn trong `DATA_DIR`, API/worker dùng chung thư mục |
| Redis | Queue; job state, checkpoint hai write stage, retry, lease, compensation, counts và timeline; không cache chat |
| Qdrant | Một collection; dense/BM25; chunk ID, ordinal, heading path, source/search text, source URI, job ownership, token count, liên kết trước/sau |
| Neo4j | Document/Chunk, CONTAINS/NEXT; chưa lưu heading_path và chưa được retrieval dùng để mở rộng context |
| Hierarchy chunk | Parent hiện null, ancestor/children rỗng; contract CHILD_OF có nhưng luồng mặc định chưa tạo cạnh |
| Metrics | RAM từng API process, tối đa 200 trace hoàn tất gần nhất; mất khi restart |

Index mới thay dữ liệu file cũ, không lưu lịch sử document/version. Job ID phục vụ lifecycle/ownership. Qdrant và Neo4j không có transaction chung hoặc atomic cutover.

#### Checklist baseline

- [x] Base RAG một file và chat stateless có trong code.
- [x] Không có auth/ACL/KEV, tenant/KB/version trong contract runtime hiện tại.
- [x] Không dùng conversation memory, chat cache, PostgreSQL, RabbitMQ hoặc MinIO.
- [x] Chunking strategies, API và các trường lưu đã mô tả trong Architecture.
- [x] Bỏ retrieval dedup; giữ bước loại hit thiếu text hợp lệ.
- [x] Chưa thiết lập CI/CD theo phạm vi hiện tại.
- [ ] Xác nhận full test suite trên commit dùng để review/deploy.
- [ ] Kiểm chứng ingestion → retrieval → chat với model providers/datastore thật.
- [ ] Kiểm chứng retry, compensation và thay file trên môi trường đích.
- [ ] Xác nhận deploy server và trạng thái MR/merge trên remote.

#### Kiểm chứng đã ghi nhận

| Kiểm tra | Kết quả đã ghi nhận | Phạm vi / giới hạn |
|---|---|---|
| `pytest tests/retrieval/test_pipeline.py -q` | 5 passed trong phiên thay đổi trước | Kiểm tra pipeline, gồm hit trùng ID vẫn đến reranker; không đại diện full suite |
| Ruff check và format check cho pipeline/test pipeline | Pass trong phiên thay đổi trước | Chỉ hai file liên quan |
| Architecture: encoding và Markdown fences | Pass khi cập nhật tài liệu | Chưa phải kiểm chứng runtime |

Các kết quả trên là bản ghi từ phiên làm việc trước, chưa chạy lại hoặc gắn với SHA kiểm chứng riêng trong lần cập nhật baseline này.

#### Chưa triển khai so với sơ đồ mục tiêu

- PDF → DeepSeek từng trang → merge Markdown; xử lý ảnh/bảng phi văn bản và đoạn văn quanh ảnh.
- Parent heading chunk chứa nhiều semantic child chunk đầy đủ.
- Neo4j context expansion theo heading/next chunk.
- Agentic RAG/ReAct, query rewrite/search nhiều vòng, MCP tool_search.
- Model/contract đầu ra chuyên MCQ; cấu hình mẫu embedding hiện là Qwen, chưa phải Harrier 0.6B.

Đây là các khoảng cách thiết kế để theo dõi; chưa tự động đưa vào phạm vi triển khai MR tiếp theo. Các MR mới được thêm phía trên baseline này.

## Mẫu cho mỗi MR tiếp theo

Sao chép mục dưới đây, điền thông tin và cập nhật bảng tổng quan:

### MR <ID> — <Tên thay đổi>

- **Link:** <URL>
- **Trạng thái:** <Chưa bắt đầu / Đang làm / Chờ review / Đã merge / Bị chặn>
- **Branch → target:** <source> → <target>
- **Commit kiểm chứng:** <SHA>
- **Cập nhật:** <YYYY-MM-DD>
- **Mục tiêu và phạm vi:** <vấn đề cần giải quyết, hành vi sau thay đổi>
- **Phụ thuộc:** <MR khác hoặc điều kiện môi trường; ghi không có nếu độc lập>

Checklist:

- [ ] Implementation đáp ứng phạm vi.
- [ ] Test/check phù hợp đã chạy; ghi lệnh và kết quả bên dưới.
- [ ] API/schema/storage thay đổi đã được cập nhật vào Architecture.
- [ ] Review findings đã xử lý hoặc ghi rõ quyết định.
- [ ] Xác nhận remote merge; ghi merge commit/link.

| Kiểm tra | Lệnh / cách kiểm tra | Kết quả | Commit |
|---|---|---|---|
| <test/lint/manual> | <command hoặc thao tác> | <pass/fail/chưa chạy và lý do> | <SHA> |

**Còn lại / blocker:** <việc cụ thể, điều kiện để tiếp tục>.

**Giới hạn / ảnh hưởng:** <API, dữ liệu, cấu hình, migration hoặc rủi ro thực tế>.

**Kết quả review / merge:** <ngày, link, commit; để chưa xác nhận nếu chưa có bằng chứng>.
