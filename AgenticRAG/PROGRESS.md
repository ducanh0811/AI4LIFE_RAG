# Tiến độ AgenticRAG

Core và API chat đã qua kiểm thử local. **Mốc đang chờ là tích hợp với collection, Harrier và LLM thật.** Ca nghiệm thu đầu tiên là câu hỏi về OPC Group, với đáp án dự kiến **B** và bằng chứng từ đoạn giải thích vai trò của Group. Kết quả test hiện tại xác nhận hành vi của code. Accuracy, p95 và thời gian chạy cả đề sẽ được đo sau khi tích hợp.

## Trạng thái hiện tại

| Hạng mục | Trạng thái | Kết quả hoặc phần cần xác nhận |
|---|---|---|
| Core hybrid search | Đã triển khai | Tái sử dụng Qdrant hybrid search với `dense`, `bm25` và RRF. Harrier có query instruction riêng cho nhánh dense. |
| Agent và mở rộng | Đã triển khai và có test | Kiểm tra trả lời trực tiếp, tìm lại và mở rộng. Giới hạn một lượt tìm bổ sung. Expand tra trước/sau, xét chunk cha và giới hạn phạm vi cùng nguồn/lần ingest. |
| Giao diện chat AI4Industry | Đã triển khai và có test API | Trang chat gọi `POST /v1/agentic/chat`. Test có ca OPC chạy qua `expand` và trả chunk nguồn, cùng ca nhập phương án không gắn nhãn. |
| OpenRouter | Đã kiểm tra danh mục công khai và test HTTP giả lập | Model Qwen3.5-4B mặc định chưa được liệt kê tại thời điểm kiểm tra. Gemma 3 4B có trong danh mục. Chưa chạy chat thật qua API key. |
| Kiểm tra local | Đã pass | Kiểm thử core và API chat bằng dữ liệu giả lập. Expand đã được kiểm tra với Qdrant trong bộ nhớ. |
| Collection, Harrier, LLM thật | Chờ tích hợp | Cần endpoint chạy được, collection mẫu và các chunk có metadata để truy nguồn. |
| Accuracy, p95 và cấu hình thi | Chờ benchmark | Chưa có số đo end-to-end trên bộ câu hỏi của đội. |

## Bằng chứng đã kiểm tra

| Kiểm tra | Bằng chứng |
|---|---|
| Điều phối | Test xác nhận lượt đầu có thể trả đáp án, gọi `search_again` hoặc gọi `expand`. ID expand ngoài context bị từ chối và core chuyển sang lượt chốt. |
| Phạm vi của expand | Qdrant trong bộ nhớ có nhiều point trùng `chunk_id` ở nguồn hoặc lần ingest khác nhau. Test xác nhận lookup chọn đúng phạm vi, bỏ chunk kề sai mục và lấy chunk cha nếu cần. |
| Gọi model và encode query | HTTP giả lập xác nhận request dùng đúng model ID, gửi tham số tắt thinking và dùng JSON mode. Query instruction chỉ được thêm cho câu hỏi. |
| Kiểm tra provider | Danh mục OpenRouter được kiểm tra ngày 04/12/2026. Qwen3.5-4B chưa được liệt kê vào thời điểm đó. Gemma 3 4B có trong danh mục. |

Xem [test AgenticRAG](../tests/test_agentic_rag.py) và [test API chat](../tests/test_frontend.py). Chạy lại từ gốc repo sau khi cài dependencies theo [hướng dẫn triển khai](DEPLOYMENT.md):

```powershell
uv run python -m pytest tests/test_agentic_rag.py tests/test_frontend.py -q
```

## Đầu vào cần bàn giao

| Đầu vào | Bên chuẩn bị | Tiêu chí nhận |
|---|---|---|
| Collection Qdrant mẫu | Nhóm ingest | Có tên collection và hai trường `dense`, `bm25`. Có một đoạn bằng chứng và ít nhất một chunk cha hoặc kề đọc được theo ID, cùng `source_uri` và `ingestion_job_id`. |
| Manifest Harrier | Nhóm ingest và người chạy model | Có checkpoint, revision, kích thước vector, metric và cấu hình encode. Endpoint `/v1/embeddings` trả vector khớp với collection. |
| Endpoint LLM | Người chạy core | Có model ID và cấu hình non-thinking hoạt động. Thử online dùng model được OpenRouter liệt kê. Chạy đúng checkpoint Qwen3.5-4B thì dùng endpoint local phục vụ model đó. |
| Bộ câu hỏi đánh giá | Nhóm dự án | Có ID, bốn lựa chọn, đáp án chuẩn và chunk hoặc trang bằng chứng nếu xác định được. Tách dữ liệu dùng chọn cấu hình khỏi tập giữ riêng. |


## Mốc triển khai và tiêu chí nghiệm thu

### M1. Nối dịch vụ và chạy ca OPC

- Xác nhận Harrier trả được embedding cho một query và Qdrant truy vấn được collection bàn giao.
- Gửi ca OPC qua giao diện chat, kiểm tra phương án được chọn và mở nguồn để đối chiếu bằng chứng. Ghi lại ID câu, đáp án, chunk nguồn, profile model và độ trễ khi đánh giá.
- Chạy với agent bật. Dùng ca đã có bằng chứng đủ để kiểm tra trả lời trực tiếp, ca đúng mục nhưng thiếu đoạn giải thích để kiểm tra `expand`, và ca cần truy vấn mới để kiểm tra `search_again`. Đối chiếu trace xem hành động được chọn có phù hợp và có giới hạn một lượt hay không.

**Đạt khi:** ca OPC trả đáp án đúng, dẫn được về chunk chứa phần giải thích, và các ca tích hợp kiểm tra được từng nhánh trên dữ liệu thật. Kết quả mẫu của M1 là đầu vào cho phân tích lỗi ở M2.

### M2. Chọn LLM và đánh giá vòng agent

1. **So model với bằng chứng chuẩn.** Giữ cùng câu hỏi, bốn lựa chọn và đoạn nguồn đã xác minh. Đo model nào chọn đáp án tốt khi có đủ dữ kiện.
2. **So model với retrieval thật.** Cố định phiên bản collection, encoder, cấu hình RRF và ngân sách context. Chạy các ứng viên bằng cùng bộ câu hỏi. So accuracy, lỗi định dạng, p95, thời gian toàn đề và VRAM nếu chạy model local.
3. **So bật và tắt agent với cùng LLM.** Đếm số câu từ sai thành đúng và từ đúng thành sai. Kiểm tra riêng số lượt `expand`, `search_again` và thời gian tăng thêm.

**Đạt khi:** có bảng kết quả theo profile và phân loại lỗi theo câu. Có thể phân biệt lỗi OCR/chunk, lỗi tìm thiếu bằng chứng, lỗi chọn context và lỗi chọn đáp án của LLM. Chốt ứng viên dựa trên accuracy của tập giữ riêng cùng điều kiện phần cứng và thời gian thi.

### M3. Quyết định về reranker

So `RRF top 6` với `RRF top 20 → rerank → top 6`, giữ nguyên LLM, tập câu hỏi, collection và cấu hình agent. Đo bằng chứng có trong tập ứng viên và bằng chứng thực sự được đưa vào context. Nếu bằng chứng thường vắng khỏi cả top 20, rà lại query hoặc index trước.

**Đạt khi:** có quyết định bật hoặc giữ tắt reranker dựa trên accuracy, thời gian cả đề và trần tổng 7B. Baseline chạy theo thứ tự RRF.

### M4. Đóng gói và tổng duyệt offline

- Lưu cấu hình đã chốt, thông tin revision và tham số model, dependencies, collection theo phiên bản, hướng dẫn khôi phục và file đề mẫu.
- Chạy trọn bộ đề qua API trên môi trường thử với Internet đã ngắt và tất cả endpoint chạy local. Kiểm tra số câu xử lý, câu lỗi, định dạng đáp án và thời gian toàn đề.
- Khi có đặc tả BTC, đối chiếu ID câu và định dạng file nộp với kết quả trả về từ API.

**Đạt khi:** gói chạy được từ môi trường sạch, cung cấp đủ đáp án hợp lệ theo đặc tả, có thể truy ngược bằng chứng và hoàn thành trong thời gian thi. Hồ sơ bàn giao gồm cấu hình, bảng benchmark, thông tin model và log tổng duyệt.

Các mốc theo thứ tự phụ thuộc. Chốt ngày hoàn thành sau khi có dữ liệu bàn giao và thời gian trên máy thử. Xem [đặc tả kỹ thuật](CORE_RAG_DESIGN.md) để đối chiếu hợp đồng dữ liệu và thiết kế benchmark.
