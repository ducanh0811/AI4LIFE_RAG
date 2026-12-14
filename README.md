# AI4LIFE RAG

AI4LIFE is a single-file RAG workspace: one FastAPI application and one Docker
image, shared with a Celery ingestion worker. See [ARCHITECTURE.md](ARCHITECTURE.md)
for the component flow and code locations.

The application indexes exactly one current source file. Each new indexing run
replaces the current Qdrant collection contents and Neo4j graph. It keeps no
previous file history. Chat turns are independent and use the current chunks.
Read existing Markdown directly from `data/`; no upload, extraction or document
processing is needed. Normalized JSON containing `{"text":"Content to index"}`
remains supported. PDF extraction remains outside this workflow.

## Local setup

Copy `.env.example` to `.env` and set the model endpoint URLs, model IDs, and
Neo4j password. Configure `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` for chat,
and `EMBEDDING_URL`, `EMBEDDING_MODEL`, `EMBEDDING_API_KEY` for both ingestion and
retrieval. An external OpenAI-compatible endpoint can serve both models. Compose
also includes a local CPU Harrier server as the default embedding endpoint. Optional
`EMBEDDING_API_KEY` and `LLM_API_KEY` are sent only to the
corresponding providers.

From Git Bash, WSL (with Docker integration), Linux or macOS:

```bash
bash run.sh
```

The script builds the shared app image once, starts services in the background,
and waits up to 600 seconds for readiness. It loads `.env` and the optional
`.env.runtime`. Existing containers are preserved so a running ingestion worker
is not restarted. Use `bash run.sh --no-build` to skip building. To apply new code
or configuration to existing containers, use `bash run.sh --recreate` when no
ingestion job is running.

Alternatively, run Compose directly in PowerShell:

```powershell
Copy-Item .env.example .env
docker compose build api
docker compose up -d --no-build --wait --wait-timeout 600
docker compose logs -f api worker
```

Open `http://localhost:8000/` for the workspace and
`http://localhost:8000/docs` for the API. Compose publishes only the API port,
bound to `127.0.0.1` by default (`API_BIND` and `API_PORT` configure it).

API and worker share `QDRANT_COLLECTION_NAME`, default `document_chunks`, and the
same embedding model and endpoint. Ingestion creates the named dense and BM25
vectors using the embedding dimension returned by the provider. Reindex when
changing the embedding model; do not query vectors from a different model.
The application image caches the tokenizer, not model weights. The TEI service
downloads Harrier weights into the persistent `embedding-cache` volume. Set the build argument
`TOKENIZER_MODEL` to match `EMBEDDING_MODEL` and rebuild when changing it.

The first start downloads the embedding model and may take several minutes.
API and worker wait for its health check. For this workspace, non-secret model
and endpoint overrides are in the ignored `.env.runtime`; keep credentials in
`.env` and start with:

```sh
docker compose --env-file .env --env-file .env.runtime build api
docker compose --env-file .env --env-file .env.runtime up -d --no-build --wait --wait-timeout 600
```

`EMBEDDING_URL=http://embedding:80/v1/embeddings` is the container address. Native
processes on the host use `http://localhost:18080/v1/embeddings` instead. The
Mistral API key belongs in `LLM_API_KEY`; the existing HTTP adapter uses its
OpenAI-compatible request shape, so the Mistral SDK is not required.

Compose uses a small local-development resource profile:

| Service | CPU limit | RAM limit |
|---|---:|---:|
| Harrier embedding | 1.5 | 2 GiB |
| API | 0.5 | 384 MiB |
| Celery worker | 1.0 | 640 MiB |
| Redis | 0.25 | 96 MiB |
| Qdrant | 0.5 | 256 MiB |
| Neo4j | 0.5 | 640 MiB |

Container RAM limits total 4,064 MiB (about 4 GiB); Docker/WSL and image builds
use additional memory. These are ceilings, not memory allocated immediately.
Harrier uses float16, two tokenizer threads and batches of up to 2,048 tokens.
The ingestion embedding batch size is four. Neo4j uses a 128–256 MiB heap and
64 MiB page cache. Redis retains queue/checkpoint data with `noeviction` and a
48 MiB data limit. The worker pool uses concurrency eight. Neo4j's container
health check probes the Bolt port without launching an extra JVM; API readiness
still verifies a real database query and authentication.

## Index one file

API and worker bind the host `./data` directory at `/app/data`. Put your existing
`.md` files there, open **Ingestion**, select a file, preview it, and run ingestion.
The page shows the source snapshot, actual chunk strategies, token counts,
source highlights, enriched text and the real Neo4j NEXT chain. More than 100
chunks are paginated; statistics describe loaded chunks. Generated artifacts
use the separate `ingestion-artifacts` volume at `/app/artifacts`.

Outside Docker, set both processes to the same `DATA_DIR` (default `./data`)
and `ARTIFACTS_DIR` (default `./artifacts/ingestion`). The seed command
writes a normalized JSON file and submits its local URI; it does not extract PDF:

```sh
docker compose exec api python -m packages.seed --text "AI4LIFE is a stateless RAG application."
```

The CLI accepts `--text` and optional `--api-url`. Its response contains
`ingestion_job_id`, `source_uri`, and `status` directly. Poll the returned ID until
`state` is `completed` before querying:

```sh
curl http://localhost:8000/v1/documents/ingestion-jobs/JOB_ID
curl -X POST http://localhost:8000/v1/retrieve -H 'Content-Type: application/json' -d '{"message":"What is AI4LIFE?"}'
curl -X POST http://localhost:8000/v1/chat -H 'Content-Type: application/json' -d '{"message":"What is AI4LIFE?","top_k":8}'
```

To submit existing Markdown through the API, place it in `data/` and use its
relative local URI (no Docker copy or JSON wrapper is required):

```sh
curl http://localhost:8000/v1/documents/sources
curl -X POST http://localhost:8000/v1/documents/ingestion-jobs -H 'Content-Type: application/json' -d '{"source_uri":"local://Mang-truyen-thong-cong-nghiep.md"}'
```

Submit one `source_uri` per job. Do not modify a submitted file while its job is
queued or running. The worker reads it, chunks the text, calls embedding, and
replaces the current indexes. Celery runs with concurrency 8; the shared index write lock still serializes ingestion jobs. Redis retains job
status, checkpoints, and retry state. Job IDs and source URIs support monitoring,
retry, inspection, and citations; they do not select a separate search corpus.
Inspection checks job ownership so an old job does not report the newer file's
chunks or graph.

`POST /v1/documents` and `POST /v1/extract` return HTTP 501;
`GET /v1/document-processing/status` reports `pdf_processing: false`.

## Query and observe

`POST /v1/retrieve` accepts `message`, `top_k` (default 8), `top_n` (default 50),
and `mode` (`hybrid`, `dense`, or `sparse`). It embeds the query when needed,
searches the one collection and takes the best `top_k` hits in descending search
score order (ties use search-hit ID). That order is preserved when building chat context.
Hybrid uses dense plus BM25 reciprocal rank fusion. There is no reranker service
or reranker configuration; old `RERANK_*` environment variables are ignored.
Document reorder was also removed; `DOCUMENT_REORDER_ENABLED` is ignored.

`POST /v1/chat` accepts only `message` and `top_k`. It calls retrieval directly
through the Python `Retriever` interface and sends fresh source context and the
question to the LLM. The response includes `answer`, `citations`, `used_retrieval`,
and measured `performance`. Citations contain `index`, `chunk_id`, and
`source_uri`. These identify context supplied to the model; they do not guarantee
that the answer cited every source. The model must answer only from the supplied
sources. If they do not contain enough information, it returns
`Không có thông tin trong knowledge base để trả lời câu hỏi này.`
An empty context returns this response directly without calling the LLM.

If retrieval is unavailable (embedding or Qdrant failure), chat reports that the
knowledge base cannot be accessed and skips the LLM call. The response includes
`fallback_reason: "retrieval_unavailable"`, and the UI labels the access failure.
The failed retrieval stage remains visible in performance telemetry. LLM failures
when answering with sources still return HTTP 502.

### Agentic RAG placeholder

`POST /v1/chat/agentic` accepts the same body as `/v1/chat` and returns HTTP 501
with `detail.code=agentic_rag_not_implemented`. The orchestration entry point and
future `tool_search` / `tool_expand_context` contracts live in
`packages/modules/chat/agentic.py`. The intended flow is:

```mermaid
flowchart LR
    Q[Question] --> P[Plan]
    P --> S[tool_search: hybrid + RRF]
    S --> E[Assess evidence]
    E -->|rewrite query| S
    E -->|expand context| G[tool_expand_context: Neo4j NEXT / heading_path]
    G --> E
    E -->|sufficient evidence or budget reached| A[Cited answer]
```

This loop is a placeholder only: no live planning, repeated tool execution,
graph expansion, or MCP server has been implemented. `/v1/chat` remains the
working single-pass RAG endpoint. Monitoring reports these statuses separately.

### Harrier 0.6B embeddings

The default embedding model and tokenizer are now
`microsoft/harrier-oss-v1-0.6b`. Compose runs this model in its `embedding` service
using `ghcr.io/huggingface/text-embeddings-inference:cpu-1.10`. An external
OpenAI-compatible server can also be selected with `EMBEDDING_URL`. Qdrant stores its
1,024-dimensional dense vectors with cosine distance alongside BM25 vectors;
this does not require Qdrant-hosted Harrier inference. The query adapter adds the
model's retrieval instruction; document/semantic-chunk embeddings remain
unprefixed. Both adapters reject the wrong Harrier vector dimension.

The [Microsoft model card](https://huggingface.co/microsoft/harrier-oss-v1-0.6b)
defines the dimension and query instruction.
[Qdrant's cloud inference catalog](https://qdrant.tech/documentation/cloud/inference/)
does not currently list Harrier; Compose serves embeddings separately with TEI.

Existing `.env` values override defaults. Set both `EMBEDDING_MODEL` and
`TOKENIZER_MODEL` to the identifier above, and use a server that actually hosts
Harrier. Rebuild the image to cache its tokenizer. Reindex your source after
switching models. If the current collection has another dimension, select a new
collection such as `QDRANT_COLLECTION_NAME=document_chunks_harrier` in both API
and worker before reindexing; the adapter refuses incompatible collections
without deleting them. No existing data is migrated automatically.

To check credential presence without printing values:

```sh
python -m packages.credentials
```

The command returns booleans for known keys only. Keys may be optional for local
unauthenticated providers; presence does not verify authentication or connectivity.

The plain HTML/CSS/JavaScript frontend requires no npm build. Playground shows
citations and measured run timing; Ingestion submits a file URI and polls real
job state; Performance shows recorded traces and service health. No sample
statistics are displayed. Messages exist only in the page DOM and disappear on
reload; previous turns are not sent to the backend.

VS Code Live Server is supported at
`http://localhost:5500/frontend/index.html`. Start the backend with
`uv run uvicorn packages.main:app --reload`. Preview on localhost, 127.0.0.1, or
IPv6 loopback ports 5500-5599 automatically calls API port 8000; backend CORS
allows those local origins. Relative asset paths work from the repository root
or `frontend/`. For another backend port, set the `api-base` meta tag in
`frontend/index.html`; leave it empty for the same origin.

`GET /v1/monitoring/metrics` retains up to 200 finished chat/retrieval traces in
one API process, resetting on restart. It stores timing, counts, errors, and
provider token usage, not questions or answers. Each API process has its own
window. `?kind=chat` or `?kind=retrieval` filters finished traces; `active` counts
all active runs. p50/p95 use nearest rank and include failed runs. Parent and
child timing overlaps, so step durations should not be summed. Usage appears
only when returned by the LLM provider; cost and TTFT are not estimated.
Health probes check Redis, Qdrant, and Neo4j independently. The frontend labels
Celery worker health as not checked rather than inferring it from Redis.

## Development

Use Python 3.12 and uv:

```sh
uv sync --locked
uv run pytest -q
uv run ruff check packages tests
uv run ruff format --check packages tests
node tests/chat_ui_explanation.cjs chat_ui/index.html
```

The lockfile pins dependencies. Test doubles live under `tests/`, and tests do
not need real model servers. Run the API with
`uv run uvicorn packages.main:app --reload` and the worker with
`uv run celery -A packages.modules.ingestion.core.celery_app:celery_app worker -l INFO --concurrency=8`.
On Windows use `--pool=solo` for the local worker. Outside Docker, configure
reachable Redis, Qdrant, and Neo4j hosts rather than Docker service hostnames.

Add modules under `packages/modules/`; keep HTTP contracts in routers, business
logic in services, infrastructure in adapters, and compose dependencies in
`packages/main.py`. The Celery task uses the same ingestion services as the API.


## Chunk inspection and NEXT expansion

- `GET /v1/documents/source?source_uri=...`: preview a Markdown source (UTF-8, up to 10 MiB).
- `GET /v1/documents/current`: current index identity and availability.
- `GET /v1/documents/ingestion-jobs/{id}/source`: immutable run snapshot.
- Existing `/chunks` inspection returns chunks in ordinal order with strategy,
  content type, offsets, original `source_span_text`, indexed `source_text`,
  `search_text` and provenance. Original spans can differ from reconstructed
  table chunks that repeat headers; the UI labels these separately.
- `POST /v1/retrieve/expand` with `{"chunk_id":"...","limit":1}` follows only
  forward Neo4j NEXT relationships; limit is 1-10. Missing/cyclic/stale targets
  report an upstream error, rather than pretending to be the last chunk.

There is no parent/child chunk hierarchy. Heading analysis remains internal to
chunking. Neo4j retains Document-CONTAINS-Chunk ownership and Chunk-NEXT-Chunk
sequence. Ordinary chat remains single-pass retrieval; expansion is an explicit
inspection action. Current-file inspection survives the Redis completed-job TTL.
Source snapshots are immutable across retries; original files are never edited.

Single-file replacement temporarily gates retrieval while indexes are changed.
A failure after destructive writes leaves retrieval unavailable until recovery;
chat labels knowledge base access failures. Concurrent worker writes are protected
by a shared OS file lock. Reindex old data to populate the new provenance fields
and remove legacy hierarchy payloads; the old named data volume is not deleted.

The **Neo4j Graph** tab displays stored Document/Chunk nodes and NEXT/CONTAINS
relationships, with relationship filters, chunk search, pagination and property
inspection. Leave Job ID blank to follow the current indexed file.

## Prepared book chunks and benchmark

The book is prepared outside the application. The ingestion worker does not call
an LLM to split or enrich it.

1. Run python -m scripts.prepare_book --env-file .env from the repo root
   (or use .env with working LLM_* settings). This numbers source sentences,
   uses LLM semantic sectioning and creates final chunks with title, a short
   summary and 3–7 keywords. Validated calls are cached under
   artifacts/book-preparation/cache, so rerunning resumes without repeating them.
2. Review data/Mang-truyen-thong-cong-nghiep.chunks.json. The original Markdown
   is unchanged. The file includes the original text/hash, explicit chunk offsets,
   sentence/page metadata, summaries, keywords and numbered source text.
3. In **Ingestion**, refresh files, select the .chunks.json and click
   **Embedding & index chunks**. Existing ingestion preserves those boundaries,
   combines source text + summary + keywords + context for both dense and BM25
   indexing, and stores the summaries/keywords in the payload. It does not split
   or generate metadata again. Ordinary Markdown still uses the existing pipeline.
4. Inspect source/search text and metadata, then use **Benchmark** to select the
   question dataset and run retrieval or QA. Its optional semantic judge and
   history/export remain inside the same application.

The portable format is prepared-chunks-v1; input is bounded to 10 MiB. Invalid
checksums, offsets, empty chunks or missing summaries/keywords are rejected before
index writes. The full prepared input is frozen with each ingestion job so a retry
cannot accidentally fall back to splitting the source again. Source citations refer
back to the original Markdown URI. The preparation script never connects to Redis,
Celery, Qdrant or Neo4j. No separate book ingestion service is needed.

LLM_* configures the offline script; --max-tokens defaults to 8192. Its tokenizer
must match EMBEDDING_MODEL; the existing Docker image also includes the script and
cached tokenizer. API and worker continue sharing their existing data/artifact
volumes. Removed settings BOOK_ENRICHMENT_ENABLED and INGESTION_LLM_* no longer
select worker behavior.

Benchmark runs use the existing app/worker and keep their own immutable snapshots.
Evidence recall/MRR use mapped source quotes; page hit and lexical fact coverage
are proxies. Missing judge scores remain unscored. Export/compare are in the tab;
comparison requires complete successful runs and matching dataset/source/cases,
metric version and scored case sets. Table filters
apply to the current result page. See /docs for API contracts.

Run python -m pytest -q, python -m ruff check packages scripts/prepare_book.py tests
and node tests/chat_ui_explanation.cjs chat_ui/index.html. Previous evaluation notes in
docs/benchmark-validation.md are historical; automatic full-book ablation was
stopped when the workflow was simplified on 2026-12-08.
