# AI4LIFE RAG

Hỏi đáp trên tài liệu (RAG), có đọc ảnh đề, chạy hoàn toàn trên máy với một GPU.

| Thành phần | Dùng |
|---|---|
| LLM và đọc ảnh | Qwen3.5-4B trên vLLM (CUDA graph, MTP) |
| Embedding | Harrier 0.6B trên vLLM |
| Truy hồi | Qdrant (dense + BM25), Neo4j |
| Ứng dụng | FastAPI, Celery, Redis |

Hai model tổng khoảng 5,3 tỷ tham số, không quantize.

## Chạy

Code, weight và dữ liệu nằm sẵn trong image trên Docker Hub (`lop3z13k/ai4life-*:vllm-v1`).
Máy chạy chỉ cần thư mục [`deploy/`](deploy/), thực ra chỉ cần file `compose.yaml`.

### Yêu cầu

| Thứ | Yêu cầu |
|---|---|
| Hệ điều hành | Linux x86_64 (script cài đặt dành cho Ubuntu) |
| GPU | 1 GPU NVIDIA từ 24 GB, đang trống |
| Driver | 575 trở lên |
| Phần mềm | Docker, Compose v2, NVIDIA Container Toolkit |
| Đĩa | trống từ 60 GB |
| Mạng | vào được Docker Hub ở lần đầu (tải khoảng 22 GB) |
| Cổng | 9012 (giao diện) và 8000 (API) còn trống |

Đã thử trên RTX 4090, driver 580. Chưa thử trên GPU khác.

Nếu thuê Vast.ai: chọn template **Ubuntu 22.04 VM**. Instance dạng container không chạy được Docker Compose.

### Lấy file

Repo này riêng tư, máy mới cần quyền truy cập GitHub. Chọn một trong hai:

```bash
# Có SSH key hoặc token GitHub trên máy mới
git clone --depth 1 git@github.com:ducanh0811/AI4LIFE_RAG.git && cd AI4LIFE_RAG/deploy

# Hoặc chép từ máy đã có code, không cần quyền GitHub trên máy mới
scp -P <port> deploy/compose.yaml deploy/setup.sh root@<ip>:/root/
```

### Cài môi trường và chạy

```bash
sudo bash setup.sh        # kiểm GPU, cài Docker và NVIDIA Container Toolkit
docker compose up -d      # lần đầu khoảng 15 phút
docker compose ps         # chờ đến khi các service healthy
```

`setup.sh` tắt tự động cập nhật của Ubuntu. Giữ lại bằng `sudo KEEP_AUTO_UPDATES=1 bash setup.sh`.

- Giao diện: `http://localhost:9012` (dán hoặc kéo thả ảnh đề được)
- API: `http://localhost:8000/docs`
- Máy ở xa: `ssh -p <port> -L 9012:localhost:9012 -L 8000:localhost:8000 root@<ip>`

Cổng 8000 và 9012 mở trên mọi giao diện mạng và không có xác thực.

### Khi có lỗi

```bash
docker compose logs --tail 100 llm embedding api worker
docker compose down && docker compose up -d   # nạp lại lần lượt, giữ dữ liệu
docker compose down -v                        # XOÁ dữ liệu, lần sau nạp lại bản gốc trong image
```

`embedding` khởi động sau `llm` vì hai model chia chung một GPU.

### Tài liệu

Image đã có sẵn chỉ mục của tài liệu "Mạng truyền thông công nghiệp", không cần ingest lại.

Để nạp tài liệu `.md` khác (chỉ mục cũ bị thay thế; cách này **chưa được thử**), chép file vào
cả `api` và `worker` vì hai container không chung thư mục `data`:

```bash
docker compose cp tai-lieu.md api:/app/data/
docker compose cp tai-lieu.md worker:/app/data/
curl -X POST http://localhost:8000/v1/documents/ingestion-jobs \
  -H 'Content-Type: application/json' -d '{"source_uri":"local://tai-lieu.md"}'
curl http://localhost:8000/v1/documents/ingestion-jobs/JOB_ID
```

## Build và push image

Chỉ cần khi sửa code hoặc dữ liệu. Chạy từ thư mục gốc, trên máy Linux x86_64 có mạng upload tốt:

```bash
docker login -u lop3z13k
docker compose -f deploy/compose.build.yaml build
docker compose -f deploy/compose.build.yaml push app llm embedding qdrant neo4j
```

Sửa riêng code ứng dụng thì chỉ cần `build app-base app` rồi `push app`.

## Phát triển

Python 3.12 và uv. Test không cần model thật.

```bash
uv sync --locked
uv run pytest -q
node tests/chat_ui_explanation.cjs chat_ui/index.html
```

Chạy ngoài Docker: chép `.env.example` thành `.env`, trỏ tới server model, Redis, Qdrant, Neo4j rồi:

```bash
uv run uvicorn packages.main:app --reload
uv run celery -A packages.modules.ingestion.core.celery_app:celery_app worker -l INFO
uv run python chat_ui/server.py
```

| Thư mục | Nội dung |
|---|---|
| `packages/` | ứng dụng; module nằm trong `packages/modules/` |
| `chat_ui/` | giao diện chat |
| `data/` | tài liệu nguồn, chunks và bộ câu hỏi |
| `docker/` | image Qdrant và Neo4j kèm dữ liệu seed |
| `deploy/` | compose để chạy, compose để build, script cài đặt |
| `scripts/` | chuẩn bị tài liệu, đo đạc |

## API chính

| Endpoint | Việc |
|---|---|
| `POST /v1/chat` | `message`, `options`, `top_k`, `thinking`, `explain`, `answer_mode` |
| `POST /v1/chat/ocr` | đọc ảnh đề thành câu hỏi và phương án |
| `POST /v1/chat/vlm` | trả lời trực tiếp từ ảnh đề |
| `POST /v1/retrieve` | truy hồi đoạn nguồn (`hybrid`, `dense`, `sparse`) |
| `POST /v1/documents/ingestion-jobs` | đánh chỉ mục một file trong `data/` |
| `GET /health/ready` | trạng thái API |

## Nhánh sao lưu

- `backup/compose-cu`: bản trước khi dọn (compose cũ, `run.sh`, tài liệu, ghi chú).
- `backup/main-cu`: nhánh `main` cũ.
