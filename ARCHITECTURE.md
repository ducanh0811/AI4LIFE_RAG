# Current architecture

AI4LIFE is a modular monolith with one FastAPI process and a Celery worker
sharing the same code and Docker image. It indexes one current source file.

```mermaid
flowchart TB
    Web[HTML / CSS / JavaScript workspace]
    Chat[Stateless chat API]
    Retrieve[Retrieval pipeline]
    Ingest[Ingestion API and inspection]
    Monitor[Metrics and health API]
    PDF[PDF placeholder: HTTP 501]
    Worker[Celery worker: concurrency 1]
    Redis[(Redis queue and job checkpoints)]
    Files[(Shared DATA_DIR: normalized JSON)]
    Qdrant[(One Qdrant collection: current file)]
    Graph[(One Neo4j graph: current file)]
    Embed[Embedding provider]
    Rerank[Rerank provider]
    LLM[LLM provider]
    Web --> Chat
    Web --> Ingest
    Web --> Monitor
    Chat -->|Python interface| Retrieve
    Chat --> LLM
    Retrieve --> Embed
    Retrieve -->|dense + BM25 RRF| Qdrant
    Retrieve --> Rerank
    Ingest --> Redis
    Redis --> Worker
    Files --> Worker
    Worker --> Embed
    Worker -->|replace current chunks| Qdrant
    Worker -->|replace current structure| Graph
    Ingest -->|job-owned inspection| Qdrant
    Ingest -->|job-owned inspection| Graph
    Monitor -->|independent health probes| Redis
    Monitor --> Qdrant
    Monitor --> Graph
```

The normalized input file contains only `text`. Job submission accepts one
`source_uri`; the response is `{ingestion_job_id, source_uri, status}`. API and
worker mount the same data directory. Redis stores async lifecycle and retry
checkpoints. Indexing replaces the current chunks and graph; previous file
history is not retained. Job ownership prevents inspection of an older job from
returning a newer file's content.

Ingestion and retrieval use `QDRANT_COLLECTION_NAME` (default `document_chunks`).
Retrieval searches this collection directly without data selection filters.
The pipeline preserves query embedding, dense/BM25 fusion, deduplication,
reranking, and context reordering. Neo4j stores a current Document root with
Chunk nodes and CONTAINS, CHILD_OF, and NEXT relationships. Retrieval/chat read
Qdrant; Neo4j inspection and health checks run independently.

Chat accepts `message` and `top_k`, calls the retrieval Python interface, and
sends two fresh messages to the LLM. Citations identify the supplied chunks and
source URI. No conversation is persisted. Metrics retain at most 200 finished
traces per API process and only display measured values. PDF extraction is a
placeholder and does not silently feed ingestion.

| Component | Code location |
|---|---|
| App composition, lifespan, health, static frontend | `packages/main.py` |
| PDF placeholder | `packages/modules/documents/api.py` |
| Ingestion API | `packages/modules/ingestion/api/routes/documents.py` |
| Job/chunk/graph inspection | `packages/modules/ingestion/services/inspection.py` |
| Worker lifecycle | `packages/modules/ingestion/services/celery_tasks.py` |
| Chunking and indexing | `packages/modules/ingestion/services/` |
| Model/store adapters | `packages/modules/ingestion/integrations/` |
| Retrieval pipeline | `packages/modules/retrieval/services/pipeline.py` |
| Retrieval module interface | `packages/modules/retrieval/public.py` |
| Stateless chat | `packages/modules/chat/service.py` |
| Plain frontend | `frontend/` |
| Measured workflow telemetry | `packages/observability.py` |
| Metrics, configuration, independent health checks | `packages/modules/monitoring/api.py` |
| Shared logging | `packages/logging.py` |
| API, worker, stores, shared data volume | `compose.yaml` |

Business logic belongs in services, infrastructure access in adapters, and
cross-module interfaces in `public.py`. Compose the dependencies in `main.py`.
