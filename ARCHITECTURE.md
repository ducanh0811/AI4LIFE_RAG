# Current ingestion update - 2026-12-06

Existing UTF-8 Markdown in host data/ is read directly by API/worker via
./data:/app/data. No upload or document-processing phase is implemented or
required. Normalized JSON remains supported. Durable source snapshots and
inspection results live in the separate ingestion-artifacts:/app/artifacts volume,
independent of Redis's one-hour completed-job TTL.

Chunk contracts are flat: no parent_chunk_id, ancestor_chunk_ids,
child_chunk_ids or CHILD_OF. Internal heading trees still guide chunking/enrichment.
Neo4j stores Document-CONTAINS-Chunk ownership and Chunk-NEXT-Chunk sequence only.
POST /v1/retrieve/expand follows forward NEXT with a 1-10 hop bound and checks the
index generation before and after reading. It hydrates content from Qdrant and
reports stale, cyclic or missing targets as errors. This is explicit expansion;
the normal chat path remains single-pass retrieval.

GET /v1/documents/sources and /source provide existing-file selection/preview.
GET /v1/documents/current and /ingestion-jobs/{id}/source expose current state
and immutable source. Chunk inspection pages are ordinal-sorted and include
chunking_strategy, content_type, start_offset, end_offset, provenance, source_span_text,
source_text and search_text. Offsets are Unicode code points, start inclusive/end
exclusive; the browser converts them correctly for emoji. Reconstructed table
bodies are labeled separately from the original highlighted span.

The worker snapshots source before chunking and retains it on retry. A shared
OS file lock serializes replacements. Before destructive writes, an atomic current
manifest gates retrieval/expansion until both stores and artifacts are coherent.
A failed replacement does not promise to preserve the previous live index.
The frontend shows the actual source/chunks, strategies, provenance, paginated
statistics, NEXT chain, timeline, retry, and current-file restoration after reload.

The older baseline sections below should be read with this update; legacy
parent/child fields and documents-data mount descriptions are superseded.

---

﻿# AI4LIFE RAG — Workflow, API và dữ liệu lưu trữ

Tài liệu mô tả source code tại ngày 2026-12-05, kèm đối chiếu với `rag_workflow.excalidraw`. Cấu hình mẫu và chức năng có trong code không đồng nghĩa các model/server đã được kiểm chứng end-to-end.

## 1. Phạm vi

Ứng dụng là modular monolith: một FastAPI API và một Celery worker dùng chung code/image. Frontend dùng HTML/CSS/JavaScript thuần.

- Index đúng một file hiện tại; ingestion mới thay thế index cũ, không giữ lịch sử file/version.
- Đầu vào thực tế là JSON chứa `text` đã chuẩn bị dưới dạng text/Markdown.
- PDF processing là placeholder, chưa tự chuyển PDF sang ingestion.
- Chat stateless, không có backend conversation memory/history hoặc cache câu trả lời.
- Không có tenant, knowledge base, document version, auth, ACL, KEV routing, PostgreSQL, RabbitMQ hoặc MinIO.
- Redis phục vụ queue, checkpoint, retry và monitoring ingestion.
- Chưa có CI/CD; Compose dùng để chạy các thành phần runtime.
- “Train một file” ở đây là chunking + embedding + indexing, không fine-tune trọng số model.

## 2. Kiến trúc tổng thể

```mermaid
flowchart TB
    FE[Frontend: chat / monitoring] --> Chat[Chat API]
    FE --> Ingest[Ingestion API / inspection]
    FE --> Monitor[Monitoring API]
    PDF[PDF API: placeholder 501]
    Ingest --> Redis[(Redis: queue / checkpoint)]
    Redis --> Worker[Celery worker: concurrency 1]
    File[(DATA_DIR: JSON chứa text)] --> Worker
    Worker --> Chunk[Markdown chunking / enrichment]
    Chunk --> Embed[Embedding provider]
    Embed --> Qdrant[(Qdrant: dense + BM25)]
    Chunk --> Graph[(Neo4j: Document / Chunk / NEXT)]
    Chat --> Retrieve[Retrieval: embed / hybrid / top-k]
    Retrieve --> Embed
    Retrieve --> Qdrant
    Chat --> LLM[LLM provider]
    Ingest -->|inspection| Qdrant
    Ingest -->|inspection| Graph
    Monitor --> Redis
    Monitor --> Qdrant
    Monitor --> Graph
```

Neo4j hiện được ghi bởi ingestion và đọc để inspection. Retrieval/chat chưa dùng Neo4j mở rộng context.

## 3. Workflow ingestion

### 3.1. Chuẩn bị nguồn và enqueue

Tạo file UTF-8 dưới `DATA_DIR`, ví dụ `data/manual/input.json`:

```json
{"text":"# Hướng dẫn\n\nNội dung tài liệu..."}
```

`text` bắt buộc có nội dung khác khoảng trắng; schema từ chối trường dư. Không cần metadata, tenant, document ID hoặc version từ người gửi.

Gửi `source_uri=local://manual/input.json`. URI được giải quyết bên trong `DATA_DIR`; API và worker phải cùng truy cập được file. API này nhận đường dẫn, chưa upload file/PDF từ browser.

Dispatcher tạo UUID `ingestion_job_id`, lưu operation Redis trước, rồi enqueue task Celery cùng ID. HTTP 202 chỉ xác nhận nhận job. Ghi operation và enqueue là hai thao tác riêng, không có transaction chung.

### 3.2. Các bước worker

| Stage | Xử lý | Đầu ra |
|---|---|---|
| `source.read` | Đọc JSON local, validate schema | `text` |
| `chunking` | Parse Markdown heading/prose/table/code/list; chia theo token | Content chunks và thông tin cấu trúc |
| `section_tree` | Dùng section tree do router xây dựng | Heading context và content chunks |
| `search_enrichment` | Ghép heading/context vào text phục vụ search | `source_text`, `search_text` |
| `index_bundle` | Embed search text theo batch, gắn thứ tự và liên kết | Bundle trung gian cho hai datastore |
| `index_projection` | Tạo Qdrant points và Neo4j projection | Payload chuẩn bị ghi |
| `qdrant.upsert` | Thay thế các point hiện tại, lưu checkpoint | Dense vector, BM25, payload |
| `neo4j.upsert` | Thay thế graph hiện tại trong transaction Neo4j | Document, Chunk, relationships |
| Hoàn tất | Lưu completed và counts | Record để polling |

`source_text` là nội dung chunk gốc. `search_text` bổ sung heading/context để embedding và BM25; enrichment không phải LLM sinh thêm kiến thức.

### 3.3. Chunking strategies và hierarchy

Block vừa giới hạn được giữ nguyên. Prose dài mới xét semantic splitting; code/table/list dùng splitter phù hợp. Semantic splitting có điều kiện và fallback khi không đủ điều kiện hoặc encoder lỗi.

| Cấu hình mặc định | Giá trị | Ý nghĩa |
|---|---:|---|
| `chunk_hard_max_tokens` | 900 | Giới hạn cứng chunk đầu ra |
| `chunk_semantic_min_tokens` | 1200 | Block prose tối thiểu để xét semantic |
| `chunk_semantic_min_paragraphs` | 5 | Số đoạn tối thiểu để xét semantic |

Không phải mọi section đều semantic split. Chưa có mô hình đầy đủ “parent heading chunk chứa nhiều semantic child chunk”. Heading hierarchy chủ yếu là metadata/context; bundle hiện đặt parent/ancestor/child content chunk thành null/rỗng.

#### Router và thứ tự chọn strategy

`ChunkingRouter` hiện đăng ký format Markdown và chọn `MarkdownStructureChunker`. Plain text đầu vào cũng được xử lý trong biểu diễn Markdown này; chưa có strategy riêng cho PDF/HTML. Chunker phân tích heading/section và nhận diện block trước khi chọn cách chia theo loại nội dung.

```mermaid
flowchart TD
    Input[Text / Markdown] --> Parse[Phân tích heading / section / block]
    Parse --> Empty{Block rỗng?}
    Empty -->|Có| Skip[Bỏ qua]
    Empty -->|Không| Continued{Table nối trang có header kế thừa?}
    Continued -->|Có| Table[Table splitter: phục hồi header]
    Continued -->|Không| Fits{Trong hard max?}
    Fits -->|Có| Keep[Giữ nguyên block]
    Fits -->|Không| Type{Loại block}
    Type --> Prose[Prose: semantic nếu đủ điều kiện]
    Prose --> Fallback[Fallback khi semantic không dùng được]
    Type --> Code[Code splitter]
    Type --> Table
    Type --> List[List splitter]
    Type --> Other[Other: line / whitespace / hard split]
```

#### Strategy theo loại block

| Strategy | Cách chia | Nội dung/context được giữ |
|---|---|---|
| Heading-aware structure | Xây section tree theo heading; gắn heading path cho content chunk | Heading là ngữ cảnh cấu trúc, không mặc định tạo một parent chunk được embed |
| Block vừa hard max | Giữ cả block, không chia thêm chỉ để đạt target | Loại nội dung và source offsets |
| `markdown-prose-semantic-v1` | Embed các paragraph, tính khoảng cách giữa paragraph kề nhau, chọn ranh giới theo percentile và ghép nhóm có kiểm tra token | Các đoạn có ngữ nghĩa gần nhau được nhóm khi đáp ứng validation |
| `markdown-prose-v1` | Khi semantic không dùng được: ưu tiên ranh giới đoạn → câu → dòng → khoảng trắng → hard split | Ưu tiên ranh giới đọc tự nhiên trước khi cắt cứng |
| `markdown-code-v1` | Ưu tiên code boundary, dòng trống, dòng rồi khoảng trắng; trừ token fence khỏi ngân sách body | Với fenced code, thêm lại opener/language và closer cho từng mảnh; đánh dấu synthetic wrapper |
| `markdown-table-v1` | Chia theo hàng và lặp header; xử lý hàng/cell quá dài; bảng quá rộng có thể chia theo nhóm cột | Schema/header cần thiết để hiểu từng phần; có provenance cho phần tái dựng |
| `markdown-list-v1` | Pack các top-level item; item quá dài tiếp tục chia theo dòng/khoảng trắng rồi cắt cứng | Ưu tiên giữ item nguyên vẹn; fragment quá dài được đánh dấu |
| `markdown-other-v1` | Dòng → khoảng trắng → hard split | Fallback cho nội dung không nhận diện được hoặc block cần hạ cấp |

Table tiếp nối sau page break có thể kế thừa header và đi qua table splitter ngay cả khi phần rows còn lại vừa hard max. Đây là xử lý text/Markdown đã có, không nhận dạng ảnh bảng hoặc tự suy luận cấu trúc từ PDF.

#### Điều kiện và fallback của semantic splitting

Semantic splitter chỉ được xét khi prose vượt hard max. Ngoài ra cần bật `chunk_semantic_enabled`, có dense encoder, circuit chưa mở, đủ `chunk_semantic_min_tokens` và `chunk_semantic_min_paragraphs`.

Khi encoder lỗi, circuit mở cho instance splitter để tránh gọi lặp dịch vụ lỗi. Khi thiếu điều kiện hoặc semantic output không hợp lệ, chunker dùng prose fallback. Các lý do có thể gồm `disabled`, `encoder_unavailable`, `circuit_open`, `below_min_tokens`, `below_min_paragraphs`, `embedding_error`; validation output có thể tạo thêm lý do fallback.

#### Giới hạn token, context và provenance

- Chunker kiểm tra output không rỗng và hard token limit; các mảnh có source offsets để truy nguồn. Việc pack các đơn vị cố gắng giữ ranh giới; nếu không còn separator phù hợp thì hard split theo ngân sách tokenizer.
- Khi prose đứng ngay trước code/table trong cùng section, chunker có thể lấy câu cuối làm `context_prefix` nếu vừa giới hạn `chunk_context_prefix_max_tokens`. Đây không phải cơ chế lấy cả đoạn trên/dưới ảnh như sơ đồ mục tiêu.
- Heading path và context prefix được dùng ở search enrichment; source text và search text có thể khác nhau.
- Source offsets, strategy và provenance giúp xử lý nội bộ các fragment/synthetic wrapper; không phải mọi trường nội bộ đều được lưu ra datastore. Payload Qdrant và graph được chọn tường minh theo phần 6.
- Chunking không dùng sliding-window overlap chung cho mọi block; việc lặp table header/code fence là ngữ cảnh cấu trúc của strategy tương ứng.

### 3.4. Lifecycle, retry và tính nhất quán

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> processing: worker claim lease
    processing --> completed: ghi hai datastore hoàn tất
    processing --> pending: lỗi tạm thời và còn retry
    processing --> failed: lỗi terminal
    failed --> pending: manual retry đủ điều kiện
```

- Celery mặc định tối đa 3 retry, khoảng chờ cấu hình mặc định 1 giây.
- Redis lease ngăn execution trùng cùng job; lease mặc định 3600 giây. Worker concurrency mặc định 1.
- Write stage completed có checkpoint để resume; các bước đọc/chunking/embedding có thể chạy lại.
- Terminal failure có compensation nếu đã có khả năng ghi index: xóa dữ liệu thuộc job lỗi. Khi cả hai write đã completed thì bảo vệ dữ liệu hoàn chỉnh.
- Job ID dùng theo dõi execution và ownership khi inspection/rollback; không phải document version.
- Qdrant và Neo4j không có transaction chung. Trong lúc cập nhật hoặc khi lỗi có thể không đồng bộ; không có chuyển index atomically cho chat.
- Ingestion thay thế file cũ, không giữ bản index cũ để restore. Job cũ có thể còn status nhưng không còn nội dung inspection.

## 4. Workflow retrieval và chat

```mermaid
flowchart LR
    Q[Câu hỏi] --> E[Query embedding]
    E --> H[Qdrant dense + BM25 / RRF]
    H --> D[Bỏ hit không có text]
    D --> R[Search-order top_k]
    R --> C[Ghép context / đánh số nguồn]
    C --> L[Một lần gọi LLM]
    L --> A[Answer / citations / performance]
```

1. Search một collection `QDRANT_COLLECTION_NAME`, mặc định `document_chunks`; không lọc tenant/KB/version.
2. Mode hybrid kết hợp dense và BM25 bằng RRF tại Qdrant. Dense chỉ tìm vector; sparse chỉ BM25 và bỏ query embedding.
3. Mặc định lấy `top_n=50` candidates; text ưu tiên `source_text`, rồi `search_text`, rồi `text`. Retrieval không dedup: giữ các hit trùng ID trong giới hạn top_n.
4. Chọn `top_k` theo điểm search/RRF giảm dần; nếu bằng điểm thì theo ID. Giữ nguyên thứ tự này trong context, không rerank hoặc reorder.
5. Chat gọi retrieval một lần, ghép tối đa 24.000 ký tự context mặc định; mỗi passage tối đa 6.000 ký tự.
6. LLM nhận hai message mới: system chứa hướng dẫn/sources và user chứa câu hỏi hiện tại.
7. Trả answer, citations và performance. Agentic RAG chỉ là placeholder tại `packages/modules/chat/agentic.py`; `/v1/chat/agentic` trả HTTP 501. Chưa có agent loop, query rewrite, automatic graph expansion in chat, MCP hoặc MCQ output contract chạy thật.

Prompt cho phép trả lời câu hỏi chung bằng kiến thức model khi nguồn không đủ, nhưng không bịa citations. Citations response liệt kê nguồn đưa vào context; chưa kiểm chứng từng nguồn đã được model thực sự trích trong answer.

## 5. API

Prefix nghiệp vụ là `/v1`. Swagger: `/docs`; OpenAPI JSON: `/openapi.json`.

### 5.1. Danh sách endpoint

| Method | Endpoint | Chức năng |
|---|---|---|
| GET | `/` | Frontend HTML |
| GET | `/assets/{path}` | CSS/JS/assets |
| GET | `/health/live` | Process sống: `status=ok` |
| GET | `/health/ready` | Ping Redis/Qdrant/Neo4j, lỗi trả 503 |
| GET | `/v1/document-processing/status` | `mode=placeholder`, `pdf_processing=false` |
| POST | `/v1/documents` | PDF placeholder, 501 |
| POST | `/v1/extract` | PDF placeholder, 501 |
| POST | `/v1/documents/ingestion-jobs` | Enqueue một source URI, 202 |
| GET | `/v1/documents/ingestion-jobs/{id}` | Status, lỗi, counts, timeline |
| POST | `/v1/documents/ingestion-jobs/{id}/retry` | Requeue failed job đủ điều kiện, 202 |
| GET | `/v1/documents/ingestion-jobs/{id}/chunks` | Qdrant inspection; limit mặc định 50, 1–200; offset tùy chọn |
| GET | `/v1/documents/ingestion-jobs/{id}/graph` | Graph inspection |
| POST | `/v1/retrieve` | Passages, chưa gọi LLM trả lời |
| POST | `/v1/chat` | Retrieval + LLM |
| GET | `/v1/monitoring/configuration` | Collection/model names, single-pass chat, agentic placeholder/PDF/memory flags |
| GET | `/v1/monitoring/health` | Health từng service; worker `not_checked` |
| GET | `/v1/monitoring/metrics` | Metrics gần đây; tùy chọn `kind=chat` hoặc `kind=retrieval` |

Readiness chưa kiểm tra đầy đủ model providers hoặc worker. Monitoring probe từng datastore riêng, không yêu cầu tất cả cùng thành công.

### 5.2. Ingestion

Request:

```http
POST /v1/documents/ingestion-jobs
Content-Type: application/json

{"source_uri":"local://manual/input.json"}
```

Response 202:

```json
{"ingestion_job_id":"<uuid>","source_uri":"local://manual/input.json","status":"queued"}
```

Status response gồm `ingestion_job_id`, `source_uri`, `state`, `attempt_count`, `last_error`, `failure_stage`, `retryable`, `compensation_state`, `chunk_count`, `qdrant_point_count`, `graph_node_count`, `graph_relationship_count`, `steps`.

Mỗi step: `name`, `group`, `status`, `started_at_ms`, `ended_at_ms`, `duration_ms`, `detail`. Counts có thể null trước khi hoàn tất.

Chunks response: `{ingestion_job_id, chunks, next_offset}`. Chunk view gồm `point_id`, `chunk_id`, `ordinal`, `heading_path`, `token_count`, `text`, `metadata`; không trả dense vector.

Graph response: `{ingestion_job_id, document, chunks, relationships}`. Relationship view gồm `type`, `source`, `target`, `properties`.

Inspection chỉ nhận completed job. Khi job mới thay dữ liệu, chunks job cũ có thể rỗng, graph có thể 404. Status cũng 404 sau khi record Redis hết TTL. Manual retry yêu cầu job failed, retryable và compensation ở trạng thái cho phép resume.

### 5.3. Retrieval

```json
{"message":"Nội dung tài liệu nói gì?","top_k":8,"top_n":50,"mode":"hybrid"}
```

| Trường | Validation / mặc định |
|---|---|
| `message` | 1–16.000 ký tự, không chỉ khoảng trắng |
| `top_k` | 1–50, mặc định 8 |
| `top_n` | 1–500, mặc định 50, phải >= top_k |
| `mode` | hybrid / dense / sparse; mặc định hybrid |

Response: `{query, results, performance}`. Mỗi result: `chunk_id`, `score`, `text`, `heading_path`, `source_uri`, `ordinal`, `token_count`, `metadata`, `score_provenance`. Metadata chứa payload index; score provenance mô tả nguồn điểm search/RRF.

### 5.4. Chat

Request:

```json
{"message":"Giải thích nội dung tài liệu","top_k":8}
```

Response ví dụ, performance được rút gọn:

```json
{
  "answer":"Nội dung trả lời [1]...",
  "citations":[{"index":1,"chunk_id":"<chunk-id>","source_uri":"local://manual/input.json"}],
  "used_retrieval":true,
  "performance":{"trace_id":"<id>","kind":"chat","total_ms":123.4}
}
```

Message và top_k có giới hạn như retrieval. Không nhận history/session ID; schema từ chối trường dư. `used_retrieval` nghĩa là có nguồn trong context, không phải xác nhận agent hoạt động hoặc câu trả lời chính xác.

### 5.5. Lỗi

| HTTP | Trường hợp |
|---|---|
| 422 | Schema sai, retry không đủ điều kiện, inspection job chưa completed |
| 404 | Không có operation hoặc graph |
| 501 | PDF placeholder |
| 502 | Các lỗi upstream/provider được handler ánh xạ |
| 503 | Datastore readiness thất bại |

App error nghiệp vụ: `{"error":{"code":"...","message":"..."}}`. Pydantic validation/HTTPException dùng `detail`; client cần xử lý cả hai.

## 6. Dữ liệu lưu trữ

### 6.1. Filesystem và queue

File JSON trong `DATA_DIR` chỉ chứa `text`. Compose mount volume `documents-data` tại `/app/data` cho API/worker. Chưa có tự upload PDF, quản lý version hoặc tự xóa file nguồn.

Celery command gồm `ingestion_job_id`, `source_uri`; command xử lý có thể có `attempt`, mặc định 0. Task ID dùng job ID. Serializer JSON, late ack, reject khi worker mất, prefetch 1. Task bỏ qua result backend; kết quả/tiến độ đọc từ operation store.

### 6.2. Redis operation hash

Key: `ingestion:op:<ingestion_job_id>`. Redis lưu giá trị chuỗi; object/list serialize JSON.

| Trường | Mục đích |
|---|---|
| `operation_id` | Cùng định danh với ingestion job ID |
| `source_uri` | Nguồn; một job ID không được đổi sang URI khác |
| `command_payload` | Command dùng retry/resume |
| `state` | pending / processing / completed / failed |
| `qdrant_state`, `neo4j_projection_state` | Checkpoint pending / completed của từng write |
| `attempt_count` | Số execution đã claim |
| `last_error`, `failure_stage` | Chẩn đoán lỗi; summary tối đa 800 ký tự |
| `retryable` | Đủ điều kiện retry |
| `compensation_state` | not_required / pending / completed / failed |
| `lease_owner`, `lease_expires_at` | Chủ execution và thời hạn lease |
| `created_at_epoch_ms`, `updated_at_epoch_ms` | Thời gian tạo/cập nhật |
| `chunk_count`, `qdrant_point_count` | Số lượng output thành công |
| `graph_node_count`, `graph_relationship_count` | Số node/cạnh thành công |
| `steps` | Timeline sub-step và timing/detail |

In-flight/failed checkpoint mặc định TTL 604.800 giây (7 ngày). Sau thành công, chuyển thành completed tombstone mặc định TTL 3600 giây (1 giờ), giữ định danh/status/attempt/error/compensation/counts/steps/timestamps; bỏ command payload, lease và write checkpoints. Completed TTL=0 xóa record ngay.

Redis không lưu chat cache/history. Compose bật AOF và `redis-data`; TTL vẫn áp dụng khi persistence bật.

### 6.3. Qdrant

Một collection `QDRANT_COLLECTION_NAME`, mặc định `document_chunks`. Một content chunk tương ứng một point.

| Thành phần | Nội dung |
|---|---|
| Point `id` | UUID xác định từ chunk ID |
| Named vector `dense` | Embedding của search_text |
| Named vector `bm25` | Sparse representation từ search_text, model qdrant/bm25 |

Payload được chọn tường minh:

| Trường | Ý nghĩa / hiện trạng |
|---|---|
| `chunk_id` | Định danh content chunk |
| `ordinal` | Vị trí trong file |
| `heading_path` | Danh sách heading bao quanh chunk |
| `source_uri` | File nguồn |
| `ingestion_job_id` | Ownership cho inspection/rollback |
| `token_count` | Số token theo tokenizer |
| `source_text` | Nội dung gốc chunk |
| `search_text` | Nội dung có context để embed/search |
| `previous_chunk_id`, `next_chunk_id` | Chunk trước/sau; đầu/cuối có thể null |

Không có tenant_id, kb_id hoặc document version. Parent/ancestor/child vẫn còn trong contract nhưng builder hiện chưa tạo hierarchy content chunk thực tế.

### 6.4. Neo4j

Một Document root và các Chunk cho file hiện tại. Upsert thay thế các node label Document/Chunk trong database cấu hình, không phân vùng nhiều tenant/tài liệu.

| Node | Thuộc tính projection |
|---|---|
| `Document` | graph_node_id=`document`, operation_id; source_uri/ingestion_job_id nếu có trong metadata chung |
| `Chunk` | graph_node_id=`chunk:<chunk_id>`, chunk_id, qdrant_point_id, operation_id, source_uri, ingestion_job_id, ordinal, token_count, parent_chunk_id |

Neo4j không lưu property null; parent_chunk_id hiện không tồn tại thực tế sau khi ghi. Khi không có content chunk, Document root vẫn được tạo nhưng metadata nguồn lấy từ chunk có thể thiếu.

| Relationship | Hướng / hiện trạng |
|---|---|
| `CONTAINS` | Document → từng content Chunk |
| `NEXT` | Chunk → chunk kế tiếp |

Constraints unique graph_node_id theo label Document/Chunk. Graph hiện không lưu heading_path, source text hoặc vector. qdrant_point_id liên kết sang Qdrant. Retrieval chưa traverse graph.

### 6.5. Metrics trong RAM API

Telemetry giữ tối đa 200 trace hoàn tất gần nhất trên mỗi API process. Restart mất dữ liệu; nhiều process không tự tổng hợp chung. Đây là operational telemetry, không lưu câu hỏi/câu trả lời.

| Nhóm | Trường |
|---|---|
| Trace | trace_id, kind, started_at, total_ms, status, error_type |
| Step | name, offset_ms, status, duration_ms |
| Usage provider nếu có | prompt_tokens, completion_tokens, total_tokens |
| Counts nếu được ghi | search_hits, returned_chunks, context_chars |
| Snapshot | scope, process_started_at, capacity, sample_count, active, successful, failed, success_rate_pct, p50_ms, p95_ms, stages, traces |

Stages aggregate name/mean_ms/samples từ các step thành công. p50/p95 dựa trên cửa sổ trace gần đây. Step có thể lồng nhau nên không cộng mọi duration để ra total. Usage thiếu từ provider là null, không tự ước lượng cost. Timeline ingestion nằm riêng trong Redis.

## 7. Cấu hình và runtime

| Thành phần | Cấu hình / entrypoint |
|---|---|
| API | packages.main:app; Compose cổng 8000, bind mặc định 127.0.0.1 |
| Worker | packages.modules.ingestion.core.celery_app:celery_app; concurrency 1 |
| Files | DATA_DIR; Compose /app/data |
| Redis | CELERY_BROKER_URL, OPERATION_STORE_REDIS_URL |
| Qdrant | QDRANT_URL, QDRANT_COLLECTION_NAME; API/worker phải khớp collection |
| Neo4j | NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, NEO4J_DATABASE |
| Embedding | EMBEDDING_URL, EMBEDDING_MODEL, EMBEDDING_API_KEY |
| Tokenizer | TOKENIZER_MODEL, TOKENIZER_LOCAL_FILES_ONLY; tương thích embedding model |
| LLM | LLM_BASE_URL, LLM_MODEL, LLM_API_KEY |

.env.example và defaults dùng `microsoft/harrier-oss-v1-0.6b` cho embedding và tokenizer. Harrier trả vector 1024 chiều; query được thêm retrieval instruction, document không thêm prefix. Model providers nằm ngoài Compose; cần server embedding hỗ trợ Harrier. `.env` hiện có vẫn override defaults và không được sửa trong thay đổi này. Khi đổi model cần rebuild tokenizer và reindex; collection khác dimension phải dùng collection mới. Xem hướng dẫn và nguồn model trong README. Reranker đã được bỏ khỏi runtime và cấu hình.

Volumes: documents-data, redis-data, qdrant-data, neo4j-data. Frontend cùng origin qua `/` và `/assets`; CORS hỗ trợ HTTP localhost/127.0.0.1/[::1] cổng 55xx cho Live Server.

## 8. Đối chiếu rag_workflow.excalidraw

| Thiết kế | Hiện trạng |
|---|---|
| PDF → DeepSeek từng page → merge Markdown | Chưa có, PDF placeholder |
| DeepSeek chuyển ảnh/bảng phi văn bản sang text và lấy đoạn quanh ảnh | Chưa có; Markdown table splitting không phải vision parsing |
| Heading chunk chứa nhiều semantic chunk | Có heading-aware chunking, semantic chọn lọc; chưa có parent–child đầy đủ |
| Harrier 0.6B | Defaults, tokenizer, query instruction và kiểm tra 1024 chiều; chưa kiểm chứng provider thật |
| Qdrant dense + BM25, hybrid + RRF | Có |
| Neo4j heading_path và next chunk | Có NEXT; heading_path ở Qdrant, chưa có ở Neo4j |
| Neo4j context expansion | Chưa có |
| Agentic RAG / ReAct, đổi query, search nhiều vòng | Code placeholder và endpoint 501; chat hiện tại retrieval một lần |
| MCP tool_search | Có protocol cho tool_search/tool_expand_context trong code placeholder; chưa có MCP server |
| Model MCQ Answer | Chưa có contract/prompt/validation chuyên MCQ |
| Rerank và context reorder | Đã bỏ cả rerank và context reorder |

Các phần còn thiếu là khoảng cách thiết kế, không phải chức năng đã tự động triển khai. Muốn đạt sơ đồ cần làm riêng PDF/vision, parent–child chunk nếu cần, graph context expansion, agent/search tool và MCQ output.

## 9. Bản đồ code

| Trách nhiệm | Vị trí |
|---|---|
| Composition, lifespan, frontend, health | packages/main.py |
| PDF placeholder | packages/modules/documents/api.py |
| Ingestion API/schema | packages/modules/ingestion/api/routes/documents.py; api/schemas.py |
| Queue dispatch | packages/modules/ingestion/services/dispatcher.py |
| Worker/retry/compensation | packages/modules/ingestion/services/celery_tasks.py |
| Ingestion orchestration | packages/modules/ingestion/services/indexing/job_processor.py |
| Chunking | packages/modules/ingestion/services/chunking/ |
| Search enrichment | packages/modules/ingestion/services/search_enrichment/ |
| Bundle/Qdrant/graph projection | packages/modules/ingestion/services/indexing/ |
| Storage/model adapters | packages/modules/ingestion/integrations/ |
| Inspection | packages/modules/ingestion/services/inspection.py |
| Retrieval pipeline | packages/modules/retrieval/services/pipeline.py |
| Hybrid/RRF adapter | packages/modules/retrieval/integrations/hybrid.py |
| Public retrieval interface | packages/modules/retrieval/public.py |
| Chat | packages/modules/chat/ |
| Monitoring/telemetry | packages/modules/monitoring/api.py; packages/observability.py |
| Frontend/runtime | frontend/; compose.yaml |

Business logic nằm trong services; truy cập datastore/model nằm trong integrations/adapters. API validate và mapping response; các module dùng public interface, main.py ghép dependency.

## 10. Book profile và benchmark

Profile `industrial_networks_llm_v1` chỉ áp dụng cho sách mạng truyền thông trong
data root. `BookSourceParser` tạo sentence/unit IDs, pages và Unicode spans;
`LLMSectioner` chọn exhaustive contiguous ranges; `BookSemanticChunker` tạo chunks;
`ContextualEnricher` sinh title/summary/keywords cho từng chunk và section prefix.
`BookPreparation` điều phối async, cache, progress và giới hạn search text trước
khi indexing saga thay index. Source snapshot không bị LLM viết lại. Qdrant dense
và BM25 cùng dùng search_text; Neo4j vẫn chỉ Document/Chunk, CONTAINS/NEXT.

Module `packages/modules/benchmark/` sở hữu dataset snapshots, source-quote mapping,
metrics, optional semantic judge, case runner, durable run store và API. Case runner
gọi retrieval/chat thật một lần, rồi mới dùng gold để chấm. Chat capture là dữ liệu
riêng từng request, gồm retrieved chunks đầy đủ và context đã cắt thực tế.

Celery task `benchmark.run` chỉ nhận run ID. Redis quản lý single-active guard,
owner lease, heartbeat, case checkpoints và metadata nhỏ; immutable source/dataset/
manifest/case files nằm trong `ARTIFACTS_DIR/benchmarks` trên volume dùng chung.
Commit case reference dùng owner CAS để worker cũ không ghi đè. Export đóng băng
references trước khi stream. Source generation/config/code guard ngăn trộn kết quả
giữa các index hoặc worker version. Frontend Benchmark đọc state từ backend và
chỉ lưu selected run ID ở localStorage.

Reference DOCX được đọc để thiết kế sectioning/enrichment; không thay đổi DOCX,
không thêm parent–child retrieval, agentic loop hoặc datastore mới. Runtime ablation
phải dùng collection/artifacts riêng và Neo4j riêng vì graph replacement hiện xóa
toàn bộ Document/Chunk trong instance đã cấu hình.
