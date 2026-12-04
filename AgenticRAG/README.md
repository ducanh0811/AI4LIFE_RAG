# AgenticRAG

Phần phụ trách trong dự án là **Core Agentic RAG**, từ câu hỏi đến đáp án có thể đối chiếu với nguồn. Core nhận bàn giao collection Qdrant đã lập chỉ mục từ nhóm ingest. Nhóm ingest xử lý PDF, chia chunk bằng BookRAG và lưu vector cùng metadata. Core tìm đoạn bằng chứng, quyết định có cần tìm thêm và dùng LLM để trả lời.

## Luồng xử lý do core phụ trách

1. **Nhận câu hỏi.** Web chat dùng prompt để chọn phương án nếu câu hỏi có lựa chọn hoặc trả lời ngắn nếu là câu tự do. Người dùng có thể gõ phương án ngay trong ô chat, kể cả khi các phương án chỉ là số hoặc từ.
2. **Tìm bằng chứng lần đầu.** Harrier 0.6B encode câu hỏi cho nhánh `dense`. Qdrant tìm từ khóa qua nhánh `bm25`. RRF gộp hai bảng xếp hạng rồi core lấy nội dung và metadata của các chunk. Baseline giữ thứ tự sau RRF.
3. **Quyết định có cần thêm bằng chứng.** Nếu đủ, LLM trả đáp án ngay. Nếu đã vào đúng mục nhưng đoạn hiện tại thiếu ngữ cảnh, `expand` đọc chunk trước và sau trong cùng mục, rồi xét chunk cha khi thiếu đoạn kề phù hợp. Nếu chưa tìm đúng mục, LLM viết query mới và `search_again` chạy lại hybrid search. Core thực thi tối đa **một** trong hai hành động bổ sung.
4. **Chốt và kiểm tra kết quả.** Sau lượt tìm thêm, core ghép đoạn cũ và mới, giới hạn context rồi gọi lại cùng LLM. Kết quả ghi đáp án, chunk nguồn, lượt tìm bổ sung và thời gian. Batch giữ trạng thái lỗi theo ID câu để rà soát.

Ví dụ, với câu *“OPC Group có vai trò gì?”*, nếu lượt đầu tìm được sơ đồ OPC, `expand` có thể lấy đoạn ngay sau hình giải thích cách OPC Group tổ chức các Item. Nếu lượt đầu chỉ tìm được nội dung về OPC Server, `search_again` có thể tìm theo query mới `OPC Group tổ chức OPC Item`.

## Cấu trúc thư mục

```text
AgenticRAG/
├── __init__.py        # Đánh dấu package Python
├── api.py             # Endpoint FastAPI dành cho màn hình chat
├── runtime.py         # Cấu hình và kết nối các thành phần cho backend
├── core.py            # Điều phối search, expand, context và xác thực đáp án
├── adapters.py        # Gọi OpenRouter và lấy chunk liên kết từ Qdrant
├── .env.example       # Mẫu cấu hình model, endpoint và ngân sách retrieval
├── CORE_RAG_DESIGN.md # Kiến trúc và hợp đồng dữ liệu với nhóm ingest
├── DEPLOYMENT.md      # Cài đặt, chạy thử và tổng duyệt offline
├── PROGRESS.md        # Phần đã làm, kết quả kiểm tra và mốc tiếp theo
└── README.md          # Tổng quan phần core và cách đọc mã nguồn
```

Đọc [`core.py`](core.py) trước để hiểu cách agent chọn hành động và tìm system prompt trong hàm `_messages()`. [`adapters.py`](adapters.py) cho biết cách gọi LLM và tra chunk liên kết. [`runtime.py`](runtime.py) nối các phần đó cho [API chat](api.py). Hybrid search tái sử dụng [retriever chung của repo](../packages/modules/retrieval/services/pipeline.py). [Test core](../tests/test_agentic_rag.py) có ví dụ cho ba nhánh `answer`, `expand` và `search_again`.

## Dữ liệu vào và kết quả

Giao diện gửi câu hỏi nguyên văn đến `POST /v1/agentic/chat`. Ví dụ:

```json
{"question":"1+1 bằng mấy? 1 2 3 4"}
```

API cũng nhận `options` riêng dưới dạng danh sách hoặc bảng nhãn và giá trị. Kết quả có `answer`, `evidence` và `followup`. Màn hình chat hiển thị câu trả lời và nguồn.

## Chạy thử và đọc thêm

Qwen3.5-4B là checkpoint mặc định để benchmark. OpenRouter chưa liệt kê ID Qwen 4B tại lần kiểm tra ghi trong tài liệu triển khai. Để chạy qua OpenRouter, chọn model có trong danh mục bằng `OPENROUTER_MODEL`. Để dùng đúng Qwen 4B, cấu hình endpoint local phục vụ checkpoint này.

- [Hướng dẫn triển khai và lệnh chạy thử](DEPLOYMENT.md)
- [Tiến độ và tiêu chí bàn giao](PROGRESS.md)
- [Sơ đồ và đặc tả kỹ thuật](CORE_RAG_DESIGN.md)
