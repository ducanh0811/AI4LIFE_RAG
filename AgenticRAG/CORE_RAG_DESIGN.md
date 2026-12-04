# Thiết kế kỹ thuật Core Agentic RAG

Kiến trúc baseline đã chốt để triển khai. Checkpoint LLM, chế độ thinking và lựa chọn bật reranker được quyết định sau benchmark.

Core nhận câu hỏi, tìm bằng chứng từ index do nhóm ingest bàn giao và trả đáp án. Baseline dùng **Harrier 0.6B + BM25 + RRF trong Qdrant**, sau đó **Qwen3.5-4B** chọn đáp án. Mỗi cấu hình dùng chung một checkpoint LLM để điều phối lượt tìm bổ sung và trả lời. Core cho phép đổi checkpoint để benchmark. BookRAG chia chunk ở phía ingest. Core bắt đầu từ collection đã được lập chỉ mục.

## Luồng trả lời

```mermaid
flowchart TD
    IN["Question và options nếu có"] --> RET["Hybrid search theo câu hỏi gốc"]
    RET --> DENSE["Harrier 0.6B encode query, Qdrant dense search"]
    RET --> SPARSE["Qdrant BM25 search"]
    DENSE --> RRF["RRF gộp thứ hạng"]
    SPARSE --> RRF
    RRF --> CTX["Chọn chunk và giữ nguồn"]
    CTX --> QWEN["LLM đọc câu hỏi và bằng chứng"]
    QWEN --> ACTION{"Bằng chứng đã đủ?"}
    ACTION -->|"Đủ · answer"| OUT["Kiểm tra đáp án và ghi trace"]
    ACTION -->|"Chưa tìm đúng · search_again"| QUERY["Tìm hybrid theo query mới"]
    ACTION -->|"Đúng mục, thiếu ngữ cảnh · expand"| LINK["Đọc chunk cha hoặc chunk kề"]
    QUERY --> COMBINE["Ghép bằng chứng cũ và mới"]
    LINK --> COMBINE
    COMBINE --> FINAL["Cùng LLM chốt đáp án"]
    FINAL --> OUT
    OUT -->|"Có phương án"| MCQ["A / B / C / D"]
    OUT -->|"Câu hỏi tự do"| TEXT["Câu trả lời văn bản"]
```

Retrieval lượt đầu dùng câu hỏi gốc. Các phương án được giữ trong đầu vào LLM nếu có. Context giữ văn bản, ID chunk và nguồn. Phần văn bản truy xuất được gửi như dữ liệu để model đối chiếu. Câu đủ bằng chứng dùng một lượt gọi LLM. Các câu cần thêm ngữ cảnh được thực thi **tối đa một hành động** rồi mới gọi lượt chốt. Lượt chốt chỉ có quyền trả đáp án.

## Hợp đồng dữ liệu với ingest

| Dữ liệu | Quy ước |
|---|---|
| Collection, `dense`, `bm25` | Hai vector có tên trong cùng collection Qdrant. Chốt checkpoint và revision của Harrier, cách encode, số chiều, chuẩn hóa, metric và cấu hình BM25. Dùng query instruction tương thích với index. |
| `chunk_id`, `source_text`, `heading_path`, `source_uri` | Có trong payload Qdrant theo schema hiện tại. Core lấy `source_text` làm bằng chứng. |
| `parent_chunk_id`, `previous_chunk_id`, `next_chunk_id` | Có trong payload. Liên kết có thể trống ở ranh giới hoặc khi không có cha. |
| `ingestion_job_id`, `source_uri` | Giới hạn lookup trong cùng lần ingest và cùng tài liệu. Bỏ qua expand nếu không xác định được phạm vi hoặc liên kết không còn tồn tại. |
| `pdf_page`, ảnh nguồn | Bổ sung khi nhóm ingest xuất được dữ liệu này. Payload builder hiện có `source_uri` và chưa xuất `pdf_page` riêng. |
| Neo4j | Có quan hệ `NEXT`, `CHILD_OF` và `qdrant_point_id`. Core bản đầu lấy liên kết từ payload. Nếu dùng graph, lấy ID point từ node để đọc phần văn bản tương ứng trong Qdrant. |

Nghiệm thu bàn giao bằng một collection mẫu, manifest model embedding và một cặp chunk liên kết thật. Kiểm tra tìm đúng văn bản rồi đọc được đoạn cha hoặc đoạn kề theo ID. Tạo lại dense index khi thay encoder bằng checkpoint không tương thích.

[Schema Qdrant payload](../packages/modules/ingestion/services/indexing/index_point_builder.py) · [Schema Neo4j](../packages/modules/ingestion/services/indexing/graph_projection_builder.py)

## Hành động của agent

| Hành động | Tham số | Cách xử lý |
|---|---|---|
| `answer` | `answer`, `evidence_ids` | Trả kết quả ngay khi bằng chứng đủ. Xác thực định dạng và chỉ nhận ID đã có trong context. |
| `search_again` | `query` | Khi kết quả chưa đúng chủ đề hoặc thiếu khái niệm cần tìm. Kiểm tra query hợp lệ và khác lượt đầu, rồi chạy lại cùng hybrid retriever. |
| `expand` | `chunk_id` | Khi đã tìm đúng mục nhưng thiếu giải thích, chú giải hoặc điều kiện. Chỉ mở rộng ID đã được đưa cho agent. |

`expand` thử lấy một chunk ngay trước và một chunk ngay sau hit, ưu tiên cùng mục. Nếu các đoạn kề thiếu, trùng hoặc chưa cung cấp ngữ cảnh cần thiết, dùng phần liên quan của chunk cha trong ngân sách context. Việc xét chunk cha nằm trong cùng một thao tác `expand`. Ví dụ, hit là Hình 5.2 về OPC. Đoạn ngay sau hình giải thích OPC Group tổ chức các Item để tiện truy nhập.

Giữ các hit có ích của lượt đầu khi ghép bằng chứng mới. Khử trùng theo danh tính chunk trong lần ingest, giới hạn context và giữ ID nguồn. Hành động bổ sung sai schema, query trùng hoặc lookup rỗng dẫn tới lượt chốt bằng context hiện có. Service quản lý giới hạn lượt. `search` và `expand` triển khai dưới dạng hàm nội bộ trước. Bọc MCP nếu cần dùng chung với client khác.

## Giao diện và trace

Giao diện chat gửi `question` tới `POST /v1/agentic/chat`. API còn nhận `question_id` và `options` tùy chọn. `options` có thể là danh sách các lựa chọn hoặc một đối tượng ánh xạ nhãn tới nội dung.

Model dùng prompt để chọn phương án, kể cả khi lựa chọn chỉ là số hoặc từ gõ ngay trong câu hỏi. Model trả nhãn nếu người dùng cung cấp nhãn, hoặc trả giá trị được chọn. Câu hỏi tự do được trả lời ngắn gọn. Service kiểm tra JSON điều phối và ID bằng chứng. API trả trạng thái lỗi nếu provider thất bại hoặc phản hồi ở lượt chốt sai cấu trúc.

## Cấu hình và quyết định về rerank

- Baseline dùng `Qwen/Qwen3.5-4B` non-thinking với Harrier 0.6B, khoảng **4.6B tham số danh nghĩa**. Kiểm kê revision và số tham số thực tế của toàn bộ model khi đóng gói. Dùng endpoint local tương ứng cho encode và chat.
- Baseline đặt `RERANK_ENABLED=false`. Repo hiện bật rerank trong `.env.example` và Compose. Encoder đã chốt là `microsoft/harrier-oss-v1-0.6b`. Dịch vụ embedding local và collection bàn giao phải dùng cùng checkpoint Harrier.
- Cấu hình thử lấy **20 ứng viên RRF** và đưa **6 passage chính** vào context. Giới hạn context áp dụng cả sau khi merge để lượt tìm thêm có chi phí dự đoán được.

| Phép thử | Giữ nguyên và đo |
|---|---|
| Lợi ích của expand | So hybrid + Qwen với cùng cấu hình có expand. Kiểm tra đoạn bổ sung có cung cấp điều kiện hoặc giải thích bị thiếu. |
| Lợi ích của vòng agent | So vòng tắt và bật, giữ index, LLM và context budget. Đếm số câu sửa đúng, số câu làm sai thêm và thời gian toàn đề. |
| Lợi ích của reranker | So **RRF top 6** với **RRF top 20 → rerank → top 6**. Dùng cùng ứng viên, LLM, thiết lập reorder và agent. |

Gắn nhãn chunk bằng chứng cho một tập câu hỏi mẫu. Đo **Recall@20**, **Recall@6**, **accuracy A/B/C/D**, lỗi định dạng, p95 và thời gian cả đề. Recall@20 thấp hướng tới sửa query hoặc index. Recall@20 cao nhưng Recall@6 thấp là trường hợp đáng thử rerank. Chỉ chốt reranker khi accuracy tăng trên tập kiểm thử giữ riêng, hệ thống vẫn vừa trần 7B và chạy trong thời lượng thi.

## Benchmark nhiều LLM

Cấu hình adapter theo profile gồm model ID, revision, endpoint local, chế độ reasoning, giới hạn context và token đầu ra. Các profile dùng chung hợp đồng câu hỏi, hành động và đáp án. Mỗi lượt benchmark chỉ nạp một ứng viên LLM. Trước khi chạy, kiểm kê tham số của ứng viên cộng với Harrier và reranker nếu bật.

| Profile ban đầu | Mục đích |
|---|---|
| `Qwen/Qwen3.5-4B` non-thinking | Mốc so sánh hiện tại. |
| `Qwen/Qwen3-4B-Instruct-2507` | Đối chứng một checkpoint chuyên non-thinking. |
| `microsoft/Phi-4-mini-instruct` | Đối chứng từ họ model khác nếu runtime local đáp ứng. |
| Qwen3.5-4B thinking | Dùng cùng weights, đo riêng tác động của chế độ reasoning. |

1. **Đo khả năng chọn đáp án.** Tắt vòng agent và reranker. Cho từng model cùng câu hỏi, bốn phương án và cùng đoạn bằng chứng đã gắn nhãn. Đo accuracy và tỷ lệ đầu ra hợp lệ. Lượt này giúp nhận ra lỗi chọn đáp án ngay cả khi retrieval đã cung cấp đúng nguồn.
2. **Đo core trên bằng chứng thực tế.** Chạy lại các ứng viên với cùng snapshot index, truy vấn gốc, danh sách RRF và giới hạn context. Giữ prompt cùng nội dung, dùng chat template của từng checkpoint. So accuracy, p95 và peak VRAM trên cùng phần cứng.
3. **Đo khả năng điều phối.** Chọn các ứng viên tốt nhất từ hai lượt đầu. So mỗi model với chính nó khi vòng agent tắt và bật. Ghi tỷ lệ hành động hợp lệ, số lượt tìm thêm, số câu sửa đúng, số câu làm sai thêm và thời gian toàn đề.

Dùng validation để chọn profile và prompt, rồi kiểm tra trên tập giữ riêng trước khi chốt. Ưu tiên **accuracy A/B/C/D** trong giới hạn thời gian, VRAM và tổng ≤7B. Dùng cấu hình đã chọn làm chuẩn khi đo tác động của reranker. Nếu thử OneJev-4B ở vai trò chấm phương án, ghi thành phép thử riêng vì nó dùng giao diện quyết định khác adapter LLM.

## Thứ tự triển khai và nghiệm thu

1. **Baseline.** Dùng [retriever chung](../packages/modules/retrieval/services/pipeline.py) và [adapter OpenRouter của core](adapters.py). Xác nhận một câu có nhãn, một câu có lựa chọn không gắn nhãn và một câu hỏi tự do đều trả lời đúng định dạng tương ứng.
2. **Lookup và expand.** Lấy văn bản bằng ID và phạm vi ingest. Kiểm tra liên kết trống, trỏ sai nguồn và lấy đoạn kề quanh hình OPC.
3. **Điều phối.** Kiểm tra cả ba hành động, đáp án sai schema và giới hạn tối đa một lần tìm thêm.
4. **Benchmark và đóng gói.** Chạy câu OPC xuyên suốt, đối chiếu chunk nguồn, benchmark trên bộ câu hỏi mẫu rồi tổng duyệt cả đề với các dịch vụ local khi ngắt Internet.
