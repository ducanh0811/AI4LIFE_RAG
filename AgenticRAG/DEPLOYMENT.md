# Triển khai AgenticRAG

AgenticRAG chạy qua màn hình chat **AI4Industry**. Backend cần một collection Qdrant đã index và dịch vụ Harrier chạy sẵn. Khi phát triển, có thể dùng OpenRouter cho LLM. Bản thi dùng dịch vụ LLM local.

## 1. Chuẩn bị môi trường và dữ liệu

Repository khai báo Python 3.12 hoặc 3.13. Nếu dùng `uv`, chạy từ gốc repo:

```powershell
uv sync --frozen
Copy-Item AgenticRAG/.env.example AgenticRAG/.env
```

Lệnh sao chép chỉ dùng khi chưa có `AgenticRAG/.env`. Sửa file này để giữ cấu hình và API key trên máy. Có thể đặt biến môi trường trong shell.

| Phụ thuộc | Việc cần kiểm tra | Biến cấu hình |
|---|---|---|
| Qdrant | Core truy cập được collection có hai trường `dense` và `bm25`. Kiểm tra một chunk có `source_text` và một liên kết cha hoặc kề trong cùng lần ingest. | `QDRANT_URL`, `QDRANT_COLLECTION_NAME`, `QDRANT_API_KEY` nếu có |
| Harrier 0.6B | Endpoint tương thích OpenAI tại `/v1/embeddings`. Dùng đúng checkpoint, cấu hình embedding và số chiều của collection bàn giao. Query instruction do core thêm trước khi gọi endpoint. Nếu server đã tự thêm instruction, để trống cấu hình tương ứng ở core. | `EMBEDDING_URL`, `EMBEDDING_MODEL`, `EMBEDDING_QUERY_INSTRUCTION`, `EMBEDDING_API_KEY` nếu có |
| LLM | Dùng một model cho cả quyết định tìm thêm và trả lời. Chốt model ID theo danh mục của endpoint đang gọi và kiểm tra chế độ non-thinking. | `OPENROUTER_BASE_URL`, `OPENROUTER_MODEL`, `OPENROUTER_REASONING`, `OPENROUTER_API_KEY` khi gọi OpenRouter |

Backend chạy trực tiếp mặc định dùng Qdrant ở `127.0.0.1:6333`. Compose của repo không publish cổng Qdrant ra host. Nếu backend chạy trên host, dùng endpoint đã bàn giao hoặc publish cổng Qdrant giới hạn ở loopback. Trong cùng mạng Docker, backend có thể truy cập Qdrant theo tên dịch vụ.

## 2. Chạy thử online

Trong `AgenticRAG/.env`, điền key và chọn `OPENROUTER_MODEL` có trong danh mục. Lần kiểm tra ngày 04/12/2026 cho thấy ID mặc định `qwen/qwen3.5-4b` chưa có trên OpenRouter. Có thể dùng `google/gemma-3-4b-it` để kiểm tra đường gọi online. Để dùng đúng Qwen 4B, cấu hình endpoint local phục vụ checkpoint đó. Khởi động backend từ gốc repo:

```powershell
uv run uvicorn packages.main:app --host 127.0.0.1 --port 8000
```

Mở [giao diện AI4Industry](http://127.0.0.1:8000/), gõ *“OPC Group có vai trò gì?”* rồi gửi. Kiểm tra câu trả lời ngắn và nguồn trong sách. Có thể nhập các lựa chọn ngay sau câu hỏi mà không cần nhãn A/B/C/D. Với API ngoài, câu hỏi và các đoạn nguồn trong context được gửi đến provider. Dùng tập mẫu được phép đưa vào luồng online.

## 3. Kiểm tra kết quả

Màn hình hiển thị lời đáp và nguồn khi có. API `POST /v1/agentic/chat` trả thêm hành động tìm bổ sung để kiểm tra khi cần. Mẫu request xem ở [README](README.md). Nếu đổi model khi benchmark qua giao diện hoặc API, giữ nguyên collection và bộ câu hỏi.

| Hiện tượng | Kiểm tra trước |
|---|---|
| Model không có trong catalog | Kiểm tra ID trong danh mục provider. Cấu hình model khác hoặc dùng endpoint local phục vụ đúng checkpoint Qwen 4B. |
| Không kết nối được Qdrant hoặc Harrier | Kiểm tra URL từ đúng máy hoặc container backend, cổng, thông tin xác thực và dịch vụ đang lắng nghe. |
| Sai số chiều vector | Đối chiếu encoder, số chiều và phiên bản index mà ingest bàn giao. Nếu đổi checkpoint, tạo lại dense index tương thích. |
| Expand trả rỗng | Kiểm tra ID cha/kề, `source_uri`, `ingestion_job_id` và nội dung chunk đích. |
| Backend không đọc được đầu ra model | Xem model và tùy chọn JSON của endpoint. JSON dùng nội bộ cho hành động và nguồn. Giao diện hiển thị nội dung trả lời. |

## 4. Chạy giao diện chat

Nút Gửi gọi `POST /v1/agentic/chat` trên cùng backend. API đọc Qdrant và Harrier, chạy core rồi trả đáp án và metadata nguồn. Trình duyệt chỉ gửi câu hỏi đến backend của dự án. Key provider nằm ở cấu hình phía server.

Khi chạy FastAPI trực tiếp, backend đọc cấu hình từ `AgenticRAG/.env`, `.env` ở gốc repo hoặc biến môi trường. Khi chạy Docker Compose, đặt `OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`, `OPENROUTER_MODEL` và `OPENROUTER_REASONING` trong `.env` ở gốc repo để truyền vào dịch vụ API. Build lại image nếu image hiện tại chưa chứa thư mục AgenticRAG.

## 5. Chuẩn bị bản offline

1. Chuẩn bị weights, tokenizer, dependencies, cấu hình và collection đã index. Ghi phiên bản của từng phần và kiểm kê tổng tham số model chạy khi trả lời.
2. Chạy Harrier và Qwen trên dịch vụ local. Trỏ các URL và model ID của backend tới đúng dịch vụ. Nếu endpoint local không hỗ trợ trường `reasoning` của OpenRouter, đặt `OPENROUTER_REASONING=provider_default` và tắt thinking ở server.
3. Tổng duyệt khi ngắt Internet. Kiểm tra câu OPC và các ca mẫu qua giao diện hoặc API. Đối chiếu nguồn và kết quả. Bổ sung bước xuất định dạng nộp sau khi có đặc tả BTC.
