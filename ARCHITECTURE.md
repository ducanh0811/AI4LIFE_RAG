# Kiến trúc hiện tại

Code nằm trực tiếp tại `packages/` ở root repository. **Modular monolith**:
một FastAPI app và một Docker image; worker Celery là process riêng dùng chung image.

```mermaid
flowchart TB
    Client[Client / integration]
    subgraph Image["Một codebase / một Docker image"]
        subgraph API["FastAPI process — packages.main"]
            Web["HTML / CSS / JavaScript<br/>Chat · Ingestion · Performance"]
            Monitor["Monitoring API<br/>200 traces gần nhất / process memory"]
            PDF["documents module<br/>PDF placeholder — HTTP 501"]
            Ingest["ingestion API<br/>nhận URI, enqueue, xem trạng thái"]
            Chat["chat module<br/>mỗi request độc lập"]
            Retrieve["retrieval module<br/>hybrid → rerank → reorder"]
            Chat -->|gọi Python trực tiếp| Retrieve
        end
        Worker["Celery worker process<br/>đọc → chunk → embed → index"]
    end
    Client -->|POST /v1/documents — PDF| PDF
    Client -->|POST /v1/documents/ingestion-jobs| Ingest
    Client -->|POST /v1/chat| Chat
    Client -->|GET /| Web
    Web -->|POST /v1/chat| Chat
    Web -->|job submit / status| Ingest
    Web -->|metrics / health| Monitor
    Chat -.->|timings, counts, token usage| Monitor
    Client -->|POST /v1/retrieve| Retrieve
    Redis[("Redis<br/>queue + job checkpoints")]
    Files[("Shared DATA_DIR<br/>normalized JSON trên filesystem")]
    Qdrant[("Qdrant<br/>dense + BM25 chunks")]
    Neo4j[("Neo4j<br/>document structure")]
    Embed[Embedding endpoint]
    Rerank[Rerank endpoint]
    LLM[LLM endpoint]
    Ingest -->|enqueue / trạng thái| Redis
    Redis -->|job| Worker
    Files -->|đọc normalized JSON| Worker
    Worker -->|embedding| Embed
    Worker -->|ghi chunks| Qdrant
    Worker -->|write structure| Neo4j
    Ingest -->|inspect graph| Neo4j
    Monitor -->|health probe| Neo4j
    Retrieve -->|query embedding| Embed
    Retrieve -->|hybrid search| Qdrant
    Retrieve -->|rerank passages| Rerank
    Chat -->|câu hỏi + context → câu trả lời| LLM
    style PDF fill:#fff4d6,stroke:#a66b00
```

Các điểm để kiểm chứng:

- **PDF dừng tại placeholder:** chưa xử lý PDF sang ingestion. Nạp normalized
  JSON qua `python -m packages.seed` hoặc copy file vào volume chung để kiểm tra RAG.
- **Local filesystem:** API và worker mount cùng `documents-data` tại `/app/data`;
  URI `local://normalized/doc.json` trỏ đến file trong thư mục này.
- **Chat → retrieval là lời gọi Python**, không có HTTP nội bộ.
- **Redis/Celery phục vụ ingestion**, không phải bộ nhớ hội thoại.
- **Neo4j stores document structure for indexing and inspection.** Retrieval/chat
  search Qdrant directly. Neo4j health probes run independently of retrieval.
- Không có auth ứng dụng, ACL, KEV, memory/history, agent registry hay enrichment service.
- Rerank có thể tắt bằng `RERANK_ENABLED=false`; nếu endpoint rerank lỗi, giữ
  thứ tự search. Model endpoints nằm ngoài ứng dụng.
- Không có CI/CD; dùng Docker Compose để chạy thủ công.

| Thành phần | Vị trí code |
|---|---|
| Lắp ghép app, lifespan và health | `packages/main.py` |
| PDF placeholder | `packages/modules/documents/api.py` |
| Ingestion API | `packages/modules/ingestion/api/routes/documents.py` |
| Đọc trạng thái / chunks / graph | `packages/modules/ingestion/services/inspection.py` |
| Logging chung cho API và worker | `packages/logging.py` |
| Worker và task lifecycle | `packages/modules/ingestion/services/celery_tasks.py` |
| Chunking / indexing | `packages/modules/ingestion/services/` |
| Retrieval pipeline | `packages/modules/retrieval/services/pipeline.py` |
| Interface giữa module | `packages/modules/retrieval/public.py` |
| Chat stateless | `packages/modules/chat/service.py` |
| FE thuần, không build | `frontend/` |
| Workflow telemetry | `packages/observability.py` |
| API metrics / health / cấu hình FE | `packages/modules/monitoring/api.py` |
| Chạy API, worker và stores | `compose.yaml` |

Thêm tính năng bằng module mới; đặt nghiệp vụ trong service, truy cập hạ tầng
trong adapter, export interface cần dùng và ghép dependency tại `main.py`.
