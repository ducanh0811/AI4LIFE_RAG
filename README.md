# AI4LIFE RAG

AI4LIFE is a single-file RAG workspace: one FastAPI application and one Docker
image, shared with a Celery ingestion worker. See [ARCHITECTURE.md](ARCHITECTURE.md)
for the component flow and code locations.

The application indexes exactly one current source file. Each new indexing run
replaces the current Qdrant collection contents and Neo4j graph. It keeps no
previous file history. Chat turns are independent and use the current chunks.
PDF extraction remains a placeholder; submit a normalized JSON file containing
only `{"text": "Content to index"}`.

## Local setup

Copy `.env.example` to `.env` and set the model endpoint URLs, model IDs, and
Neo4j password. Model servers run outside the application. Optional
`EMBEDDING_API_KEY` and `LLM_API_KEY` are sent only to the
corresponding providers.

```powershell
Copy-Item .env.example .env
docker compose up -d --build --wait --wait-timeout 300
docker compose logs -f api worker
```

Open `http://localhost:8000/` for the workspace and
`http://localhost:8000/docs` for the API. Compose publishes only the API port,
bound to `127.0.0.1` by default (`API_BIND` and `API_PORT` configure it).

API and worker share `QDRANT_COLLECTION_NAME`, default `document_chunks`, and the
same embedding model and endpoint. Ingestion creates the named dense and BM25
vectors using the embedding dimension returned by the provider. Reindex when
changing the embedding model; do not query vectors from a different model.
Docker caches the tokenizer, not model weights. Set the build argument
`TOKENIZER_MODEL` to match `EMBEDDING_MODEL` and rebuild when changing it.

## Index one file

API and worker share the `documents-data` volume at `/app/data`. Outside Docker,
set both processes to the same `DATA_DIR` (default `./data`). The seed command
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

To use your own file, copy `document.json` into the shared data directory:

```sh
docker compose exec api mkdir -p /app/data/normalized
docker compose cp document.json api:/app/data/normalized/document.json
curl -X POST http://localhost:8000/v1/documents/ingestion-jobs -H 'Content-Type: application/json' -d '{"source_uri":"local://normalized/document.json"}'
```

Submit one `source_uri` per job. Do not modify a submitted file while its job is
queued or running. The worker reads it, chunks the text, calls embedding, and
replaces the current indexes. Celery runs with concurrency 1. Redis retains job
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
that the answer cited every source. With no relevant context, the model can
answer using general knowledge without fabricated source citations.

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
`microsoft/harrier-oss-v1-0.6b`. Point `EMBEDDING_URL` at an external
OpenAI-compatible embedding server serving this model. Qdrant stores its
1,024-dimensional dense vectors with cosine distance alongside BM25 vectors;
this does not require Qdrant-hosted Harrier inference. The query adapter adds the
model's retrieval instruction; document/semantic-chunk embeddings remain
unprefixed. Both adapters reject the wrong Harrier vector dimension.

The [Microsoft model card](https://huggingface.co/microsoft/harrier-oss-v1-0.6b)
defines the dimension and query instruction.
[Qdrant's cloud inference catalog](https://qdrant.tech/documentation/cloud/inference/)
does not currently list Harrier; use your external provider.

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
node --test tests/frontend.test.mjs
```

The lockfile pins dependencies. Test doubles live under `tests/`, and tests do
not need real model servers. Run the API with
`uv run uvicorn packages.main:app --reload` and the worker with
`uv run celery -A packages.modules.ingestion.core.celery_app:celery_app worker -l INFO --concurrency=1`.
On Windows use `--pool=solo` for the local worker. Outside Docker, configure
reachable Redis, Qdrant, and Neo4j hosts rather than Docker service hostnames.

Add modules under `packages/modules/`; keep HTTP contracts in routers, business
logic in services, infrastructure in adapters, and compose dependencies in
`packages/main.py`. The Celery task uses the same ingestion services as the API.
