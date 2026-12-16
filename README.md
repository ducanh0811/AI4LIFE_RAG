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

Cả hệ thống chạy trong **một service** (`ai4life`, một container, một cổng 9012) từ một file duy nhất:
[`deploy/compose.yaml`](deploy/compose.yaml). Code, weight và dữ liệu nằm sẵn trong image trên Docker Hub.
Bên trong container chạy redis, qdrant, neo4j, hai server vLLM, api, worker và giao diện.
Nếu máy chưa có image `lop3z13k/ai4life:single-v3` thì compose tự build từ các image nguồn công khai
(`lop3z13k/ai4life-*`), không cần file nào khác.

### Yêu cầu

| Thứ | Yêu cầu |
|---|---|
| Hệ điều hành | Linux x86_64 (script cài đặt dành cho Ubuntu) |
| GPU | 1 GPU NVIDIA từ 24 GB, đang trống |
| Driver | 575 trở lên |
| Phần mềm | Docker, Compose v2, NVIDIA Container Toolkit |
| Đĩa | trống từ 100 GB |
| Mạng | vào được Docker Hub ở lần đầu (tải khoảng 22 GB) |
| Cổng | 9012 còn trống (nối vào cổng 8000 trong container) |
| Mạng Docker | `tunnel-net` đã tồn tại (máy ban tổ chức có sẵn) |

Đã thử trên RTX 4090, driver 580. Chưa thử trên GPU khác.

Nếu thuê Vast.ai: chọn template **Ubuntu 22.04 VM**. Instance dạng container không chạy được Docker Compose.

### Cài đặt và chạy

```bash
git clone --depth 1 https://github.com/ducanh0811/AI4LIFE_RAG.git
cd AI4LIFE_RAG/deploy
sudo bash setup.sh        # chỉ khi máy chưa có Docker hoặc NVIDIA Container Toolkit
docker network create tunnel-net   # chỉ khi máy chưa có mạng này, ví dụ khi tự chạy thử
docker compose up -d      # lần đầu kéo image khoảng 22 GB
docker compose ps         # healthy sau khoảng 2 phút, tới 5 phút nếu không dùng được cache biên dịch
```

`setup.sh` tắt tự động cập nhật của Ubuntu. Giữ lại bằng `sudo KEEP_AUTO_UPDATES=1 bash setup.sh`.

- Giao diện: `http://localhost:9012` (dán hoặc kéo thả ảnh đề được). Dán chữ dạng `Câu hỏi: … Đáp án: A. … B. …` thì tự tách vào các ô.
- Trong mạng `tunnel-net`: `http://duytant1-ai4i-9012:8000`
- API qua cùng cổng: `/api/chat`, `/api/ocr`, `/api/vlm`, `/api/health`
- Máy ở xa: `ssh -p <port> -L 9012:localhost:9012 root@<ip>`

Cổng 9012 mở trên mọi giao diện mạng và không có xác thực. Các cổng 8001 (llm), 8002 (embedding), 8003 (API) chỉ nghe bên trong container.

### Khi có lỗi

```bash
docker compose logs --tail 200 ai4life | grep -E "DA THOAT|Traceback"   # tiến trình nào chết trước
docker compose logs --tail 100 ai4life                                   # log có tiền tố [llm] [embedding] [api] [neo4j]...
docker compose down && docker compose up -d   # giữ dữ liệu; chờ down xong rồi mới up
docker compose down -v                        # XOÁ dữ liệu, lần sau nạp lại bản gốc trong image
```

Hai model nạp song song và chiếm khoảng 16,5 GB VRAM. KV cache đặt cố định (3 GiB và 1 GiB) nên VRAM không tăng theo card. Một tiến trình chết thì cả container thoát và compose tự dựng lại.
Không chạy `up` thay container khi vLLM đang nạp model: nếu driver GPU của máy lỗi thì container có thể không dừng được.

### Tài liệu

Image đã có sẵn chỉ mục của tài liệu "Mạng truyền thông công nghiệp", không cần ingest lại.

Để nạp tài liệu `.md` khác (chỉ mục cũ bị thay thế; cách này **chưa được thử**), chép file vào
container, rồi gọi API ngay trong container:

```bash
docker compose cp tai-lieu.md ai4life:/app/data/
docker compose exec ai4life python3 -c "import urllib.request as u;r=u.Request('http://127.0.0.1:8003/v1/documents/ingestion-jobs',b'{\"source_uri\":\"local://tai-lieu.md\"}',{'Content-Type':'application/json'});print(u.urlopen(r).read())"
```

## Build và push image

Chỉ cần khi sửa code hoặc dữ liệu. Chạy từ thư mục gốc, trên máy Linux x86_64 có mạng upload tốt:

```bash
docker login -u lop3z13k
docker compose -f deploy/compose.build.yaml build
docker compose -f deploy/compose.build.yaml push app llm embedding qdrant neo4j
```

Image `ai4life` (một service) được dựng từ các image trên bằng `deploy/compose.yaml`:

```bash
docker compose -f deploy/compose.yaml build
docker compose -f deploy/compose.yaml push
```

Image `lop3z13k/ai4life-embedding-weights:v1` chỉ chứa weight embedding (1,1 GB), để lúc build không phải kéo cả image embedding.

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
| `deploy/` | compose để chạy (một service), compose để build các image nguồn, script cài đặt |
| `scripts/` | chuẩn bị tài liệu, đo đạc |

## API chính

Qua cổng 9012 chỉ có `/api/chat`, `/api/ocr`, `/api/vlm`, `/api/health` (ánh xạ tới `/v1/chat/agentic`, `/v1/chat/ocr`, `/v1/chat/vlm`, `/health/ready`). Bảng dưới là API bên trong container.

| Endpoint | Việc |
|---|---|
| `POST /v1/chat` | `message`, `options`, `top_k`, `thinking`, `explain`, `answer_mode` |
| `POST /v1/chat/ocr` | đọc ảnh đề thành câu hỏi và phương án |
| `POST /v1/chat/vlm` | trả lời trực tiếp từ ảnh đề |
| `POST /v1/retrieve` | truy hồi đoạn nguồn (`hybrid`, `dense`, `sparse`) |
| `POST /v1/documents/ingestion-jobs` | đánh chỉ mục một file trong `data/` |
| `GET /health/ready` | trạng thái API |

## Nhánh sao lưu

- `backup/compose-8service`: bản compose 8 service (api, worker, llm, embedding, redis, qdrant, neo4j, chat-ui) đã chạy tốt.
- `backup/compose-cu`: bản trước khi dọn (compose cũ, `run.sh`, tài liệu, ghi chú).
- `backup/main-cu`: nhánh `main` cũ.
