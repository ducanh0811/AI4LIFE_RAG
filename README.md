# AI4LIFE RAG

Xem [diagram kiến trúc và bảng đối chiếu code](ARCHITECTURE.md) để kiểm chứng luồng hiện tại.

Modular monolith dựa trên phần RAG của `D:\novaria_chat`: **một FastAPI app,
một Docker image**, worker Celery dùng chung code/image.

```text
packages/
  main.py                       # lắp ghép module, lifespan, health, xử lý lỗi
  config.py                     # cấu hình ứng dụng
  logging.py                    # logging dùng chung cho API và worker
  modules/
    documents/api.py            # PDF placeholder, trả HTTP 501
    ingestion/                  # API -> Redis queue -> worker -> indexes
      api/                      # contract normalized JSON và trạng thái job
      domain/                   # chunk/index/job entities
      services/                 # chunking, embedding, indexing và retry
      integrations/             # local files, Redis, Qdrant, Neo4j, model endpoint
      core/                     # cấu hình và Celery app của module
    retrieval/
      public.py                 # interface Retriever cho module khác sử dụng
      api.py                    # HTTP API tìm kiếm
      services/pipeline.py      # embed -> hybrid -> rerank/reorder
      integrations/             # model, Qdrant
    chat/
      api.py                    # HTTP API hỏi đáp
      service.py                # một câu hỏi -> retrieval -> LLM -> câu trả lời
      model.py                  # adapter HTTP gọi LLM
  seed.py                       # nạp dữ liệu demo tường minh
tests/                          # unit/regression tests theo module
```

Chat gọi retrieval trực tiếp qua interface Python, không gọi HTTP nội bộ.
Thêm tính năng mới bằng module riêng trong `modules/`, export interface cần dùng
và nối dependency ở `main.py`. Router chỉ nhận/trả HTTP; nghiệp vụ nằm trong
service, truy cập hạ tầng nằm trong adapter. Celery task gọi nghiệp vụ ingestion
chung, không tạo một bản indexing logic riêng.

Hiện chưa có PDF extraction; không có application auth, ACL, KEV, agent registry,
enrichment, memory/history, MongoDB hay Temporal. Tenant/KB là định danh dữ liệu,
không phải kiểm tra quyền. PostgreSQL không cần cho luồng này. Neo4j lưu cấu trúc
tài liệu cho indexing và graph inspection; retrieval/chat chỉ đọc chunks từ Qdrant.

## Chạy bằng Docker Compose

Cần Docker Engine + Compose v2 trên Linux server; local có thể dùng Docker Desktop.
Model embedding, rerank và LLM là các endpoint có sẵn, không chạy weights trong app.
Nếu provider yêu cầu key, cấu hình `EMBEDDING_API_KEY`, `RERANK_API_KEY` và
`LLM_API_KEY`; các key này chỉ được gửi đến provider tương ứng.

```powershell
Copy-Item .env.example .env
# Sửa passwords và model URLs/IDs trong .env.
docker compose up -d --build --wait --wait-timeout 300
docker compose logs -f api worker
```

Linux dùng `cp .env.example .env`. Swagger ở `http://localhost:8000/docs`.
Chỉ API được publish cổng; mặc định bind loopback `127.0.0.1`. Có thể cấu hình
`API_BIND` theo mạng server. Credentials Neo4j và key của model provider
là cấu hình hạ tầng; API app không yêu cầu bearer token.

Ingestion và retrieval phải dùng cùng `EMBEDDING_MODEL`, endpoint và collection:
`TENANT_ID` là tên collection Qdrant; `KB_IDS` là mảng JSON các KB mặc định.
Model trả vector bao nhiêu chiều thì ingestion tạo collection đúng chiều đó.
Không thay model trên collection đã có dữ liệu: dùng collection mới và index lại.
Docker build chỉ cache **tokenizer**, không tải weights. Nếu đổi tokenizer, truyền
`TOKENIZER_MODEL` tương ứng khi build image và rebuild; không chỉ đổi biến runtime.

## Nạp dữ liệu khi PDF chưa có

Luồng hiện tại: normalized JSON trên filesystem -> ingestion -> retrieval -> chat.
API và worker dùng chung volume `documents-data` tại `/app/data`; chạy ngoài Docker
thì dùng `DATA_DIR=./data`. Không cần object storage hoặc credentials lưu file.
Lệnh sau chủ động tạo một tài liệu demo (không phải kết quả extract PDF):

```sh
docker compose exec api python -m packages.seed --kb-id default --text "AI4LIFE is a stateless RAG application."
```

Lệnh trả về `jobs[].ingestion_job_id`. Poll đến khi job có `state: completed`:

```sh
curl http://localhost:8000/v1/documents/ingestion-jobs/JOB_ID
curl -X POST http://localhost:8000/v1/retrieve -H 'Content-Type: application/json' -d '{"message":"What is AI4LIFE?"}'
curl -X POST http://localhost:8000/v1/chat -H 'Content-Type: application/json' -d '{"message":"What is AI4LIFE?"}'
```

PowerShell có thể dùng `Invoke-RestMethod -Method Post -Uri http://localhost:8000/v1/chat
-ContentType application/json -Body '{"message":"What is AI4LIFE?"}'` trên một dòng.
Chat trả `answer`, `citations` (các nguồn đã đưa vào prompt), `used_retrieval` và `performance`.
Mỗi request độc lập. Các nguồn không bảo đảm mô hình đã thực sự trích dẫn mọi nguồn.
Nếu không có context phù hợp, model vẫn có thể trả lời kiến thức chung.

Endpoint placeholder `POST /v1/documents` hoặc `/v1/extract` trả **501**;
`GET /v1/document-processing/status` báo `pdf_processing: false`.

Để index tài liệu chuẩn hóa của bạn, đặt file tại `/app/data/normalized/document.json`
trong volume chung rồi gọi API. Ví dụ copy từ máy local:

```sh
docker compose exec api mkdir -p /app/data/normalized
docker compose cp document.json api:/app/data/normalized/document.json
```

```json
POST /v1/documents/ingestion-jobs
{
  "tenant_id": "default",
  "kb_id": "default",
  "source_uris": ["local://normalized/document.json"]
}
```

File seed chỉ cần `{"text": "Nội dung cần index"}`. Adapter đọc file tự tạo ID/hash
trong bộ nhớ để dùng với indexing; không lưu metadata envelope vào file seed.
Tenant lấy từ job ingestion. Mỗi lần seed tạo một URI mới; không sửa file khi job
đang chờ hoặc xử lý. Contract đầy đủ `NormalizedDocumentRequest` vẫn được hỗ trợ
cho tích hợp document processing về sau. Indexing bất đồng bộ nên phải có
**worker Celery** đang chạy. Redis giữ queue/checkpoint; worker đọc file local, chia
chunks, gọi embedding và ghi Qdrant/Neo4j. Không chạy Celery Beat trong bản base.

## Phát triển và pytest

Cần Python 3.12 và [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
uv sync --locked
uv run pytest -q
uv run ruff check packages tests
uv run ruff format --check packages tests
# Chạy từng module khi phát triển:
uv run pytest tests/ingestion -q
uv run pytest tests/retrieval tests/chat tests/documents -q
```

`uv.lock` cố định dependency cho local và Docker. Test doubles nằm trong
`tests/ingestion/fakes.py`, không có fallback giả trong runtime. Test không cần
model server thật.
CI/CD sẽ được cấu hình sau.

## Giao diện chat và performance

Mở `http://localhost:8000/` sau khi chạy API. FE nằm tại `frontend/`, dùng
HTML/CSS/JavaScript thuần, không cần npm install hay bước build. FastAPI phục vụ
FE cùng origin; static assets cũng được đóng vào wheel và Docker image.

Preview bằng VS Code Live Server tại `http://localhost:5500/frontend/index.html`
cũng được hỗ trợ. Chạy backend riêng bằng `uv run uvicorn packages.main:app --reload`;
FE tự gọi API cổng `8000` khi preview từ localhost/127.0.0.1 ở cổng `5500–5599`.
Backend cho phép CORS từ các origin preview local này. Assets dùng đường dẫn tương
đối nên hoạt động cả khi Live Server mở từ root repo hoặc từ `frontend/`.
Nếu backend dùng cổng khác, đặt origin vào `<meta name="api-base" content="http://localhost:8080">`
trong `frontend/index.html`; khi deploy cùng backend, để content rỗng.

- **Playground:** gửi từng câu hỏi độc lập, xem nguồn, token usage và timeline
  embedding → search → rerank → context → LLM. Top K và KB có
  thể chọn trên màn hình. Các tin nhắn chỉ ở DOM, mất khi tải lại trang; không
  gửi history, không dùng localStorage hay cache câu trả lời.
- **Ingestion:** tạo job từ URI `local://...` của JSON đã chuẩn hóa hoặc theo dõi
  job ID có sẵn. Redis giữ queue/checkpoint/trạng thái ingestion, không cache chat.
  PDF processing vẫn là placeholder. Không có RabbitMQ hoặc PostgreSQL.
- **Performance:** số lượt thành công/lỗi, p50/p95 toàn lượt, timing từng bước,
  trace gần nhất và trạng thái API/Redis/Qdrant/Neo4j. Redis hoạt động không chứng
  minh worker đang chạy; worker hiển thị chưa kiểm tra.

`GET /v1/monitoring/metrics` giữ tối đa **200 lượt chat/retrieval đã kết thúc trong
bộ nhớ của một API process**, reset khi restart; không lưu câu hỏi/câu trả lời.
Đây là cửa sổ gần nhất, không phải thống kê toàn hệ thống. Nhiều API worker có
cửa sổ riêng. Bộ lọc `?kind=chat` hoặc `?kind=retrieval` lọc các lượt đã kết thúc;
`active` luôn đếm mọi loại đang chạy. p50/p95 dùng nearest rank và gồm cả lượt lỗi.
Các bước cha/con chồng lấp thời gian, không cộng tất cả duration thành tổng.
Token usage chỉ có khi LLM provider trả về; không ước tính cost hay TTFT.

Kiểm tra JavaScript thuần với Node nếu có: `node --test tests/frontend.test.mjs`.
Các kiểm tra API/static/telemetry đã nằm trong bộ pytest.

Chạy API trực tiếp: `uv run uvicorn packages.main:app --reload`. Chạy worker:
`uv run celery -A packages.modules.ingestion.core.celery_app:celery_app worker -l INFO`.
Ở Windows, worker dev cần `--pool=solo`; production Compose chạy Linux. Khi chạy
ngoài Docker, cấu hình các host/port hạ tầng tương ứng trong `.env`, không dùng
hostname Docker `redis`, `qdrant`, `neo4j` nếu chúng không resolve được. Khi API và
worker chạy ngoài Docker, cả hai phải dùng cùng đường dẫn `DATA_DIR`.
