# Tổng hợp toàn bộ Bugfix & Tối ưu (Ngày 2026-12-14 — Nhánh `VLM`)

Tài liệu này gộp toàn bộ **28 hạng mục** đã sửa và kiểm chứng trong phiên làm việc ngày 2026-12-14 trên nhánh `VLM` (bao gồm **20 mục từ `docs/REVIEW.md`** và **8 lỗi/tối ưu thực chiến** phát hiện qua benchmark ảnh/text và test trực tiếp trên UI).

---

## 1. Nhóm 1 — 11 lỗi ưu tiên cao từ `docs/REVIEW.md`

| Mã | Thành phần | Vấn đề gốc | Cách khắc phục | File sửa |
| :--- | :--- | :--- | :--- | :--- |
| **R26** | OCR / VLM | Ảnh câu tự luận không có phương án khiến model trả `"options": null` → HTTP 502. | Thêm `@field_validator("options", mode="before")` trên `OcrDraft` (kế thừa sang `VisionPlan`) chuyển `None` → `{}`. | `ocr.py`, `vision.py` |
| **R27** | OCR / VLM | Ảnh có nhãn chữ thường/dấu ngoặc như `a)`, `b)`, `(c)`, `D.` làm validation fail → HTTP 502. | Chuẩn hóa key khớp `^\s*\(?([A-Ea-e])\)?[\.\)\:\-\s]*$` về chữ hoa `A–E` và xóa nhãn lặp ở đầu nội dung phương án. | `ocr.py`, `vision.py` |
| **R10** | OCR / VLM | Đề có 5 phương án (`A–E`) gây lỗi 502 vì `OptionLetter` chỉ nhận `A–D` và list tối đa 4 phần tử. | Mở rộng `OptionLetter = Literal["A","B","C","D","E"]`, nhận list tối đa 5 phần tử (`zip("ABCDE", options)`), cập nhật prompt OCR/VLM sang `A–E`. | `ocr.py`, `vision.py` |
| **R11** | API | `/v1/chat/ocr` và `/v1/chat/vlm` nuốt `ChatOutputLimitError` trong nhánh `RuntimeError` thành 502 chung. | Thêm `except ChatOutputLimitError: raise` trước `except (..., RuntimeError)` ở cả 2 endpoint để trả đúng `code: "llm_output_limit"`. | `api.py` |
| **R05** | Calculator | `_format_result` dùng `f"{value:.6f}"` làm tròn số nhỏ (`1/10e9`, `512/1e10`) về `"0"`. | Dùng định dạng chữ số có nghĩa `f"{value:.10g}"` khi `|v| < 1e-3` hoặc `|v| >= 1e15`, xử lý riêng `0.0 -> "0"`, giữ 6 chữ số thập phân cho số thông thường. | `calculator.py` |
| **R12** | Calculator | `2^10` bị thực thi âm thầm là XOR bit (`8`) thay vì lũy thừa. | Bỏ `ast.BitXor` khỏi `_BINARY_OPS`, raise `CalculationError` hướng dẫn dùng `**` (hoặc `crc_mod2()` cho CRC). | `calculator.py` |
| **R13** | Calculator | Dấu phẩy thập phân tiếng Việt (`2,5*4`, `1,5 * 1000`) bị Python parse thành tuple `[2, 20]` và trả `ok`. | Thêm `_check_decimal_comma_tuples` kiểm tra AST `ast.Tuple` bằng byte offset UTF-8: chặn cặp phần tử ngăn bởi `,` không khoảng trắng kẹp giữa 2 chữ số (vẫn giữ tuple nhiều biểu thức có dấu cách như `9600 / 11, 9600 * 8 / 11`). | `calculator.py` |
| **R23** | Service | `calculate_gate` chiếm lượt 1, `calculate` lỗi ở lượt 2 thì hết `max_steps=2` không còn lượt sửa (làm sai `A037`). | Đổi vòng lặp quyết định sang `while next_step < step_limit` và cấp đúng **1 lượt sửa bổ sung** (`calc_error_bonus_used`) khi `calculate` lỗi ở lượt cuối mà chưa có kết quả tính. | `service.py` |
| **R24** | Service | Chọn "tài liệu không đề cập" (`evidence_ids: []`) → kích hoạt recovery → lượt cuối đổi sang phương án cụ thể không có bằng chứng vẫn bị chấp nhận (làm sai `C050`). | Lưu `unanswerable_fallback` khi recovery từ phương án "không đề cập"; ở bước chuẩn hóa khi `evidence_ids` rỗng, chặn phương án đoán bừa và khôi phục `unanswerable_fallback` / phương án "không đề cập" / `NO_INFORMATION`. | `service.py` |
| **R28** | Compose | `compose.yaml` quên truyền `LLM_TIMEOUT_SECONDS` và `CHAT_CONTEXT_CHARS` từ `.env` vào container. | Bổ sung cả 2 biến vào khối `&app-env` trong `compose.yaml` (áp dụng cho cả `api` và `worker`). | `compose.yaml` |
| **R30** | Prompts / Service | Chế độ giải thích (`explain=True`) làm lộ mã nội bộ `E1`, `E2` (`"Theo E1, ..."`) vào câu trả lời. | Sửa ví dụ mẫu trong `prompts.py`, thêm luật cấm nhắc `E1/E2` trong `EXPLANATION_RULE`, và thêm bộ lọc hậu xử lý `_strip_evidence_id_mentions` khi `explain=True` (bảo toàn thuật ngữ kỹ thuật như `"Kênh E1"`). | `prompts.py`, `service.py` |

---

## 2. Nhóm 2 — 9 mục từ `docs/REVIEW.md` (Bẫy MCQ, bảo mật Calculator & dọn test cũ)

| Mã | Thành phần | Vấn đề gốc | Cách khắc phục | File sửa |
| :--- | :--- | :--- | :--- | :--- |
| **R04** | Calculator | Chuỗi lũy thừa lồng nhau (`((((9**9)**9)**9))`) chiếm CPU ~2,7s+ đồng bộ trên event loop. | Thêm ngưỡng `MAX_POWER_BITS = 512` (int) và `MAX_FLOAT_POWER_BITS = 1020` (float), ước lượng bit `right * (abs(left).bit_length() - 1)` **trước** khi tính `**` (chặn tức thì `< 5 ms`, vẫn tính bình thường mọi phép tính kỹ thuật). | `calculator.py` |
| **R07** | MCQ | `_EXPLICIT_CHOICE_RE` không bắt được `"Đáp án là B"`, `"Đáp án đúng là B"`, `"Chọn phương án B"`. | Mở rộng regex hỗ trợ đầy đủ cụm tiếng Việt tự nhiên, tránh bắt nhầm mạo từ `"a"` chữ thường tiếng Anh. | `mcq.py` |
| **R16** | MCQ | `answer` trùng nguyên văn phương án ngắn/số (`"1,5 Mbit/s"`, `"4 dây"`) vẫn trả `None`. | Thêm bước so khớp nguyên văn đã chuẩn hóa (`_normalize_option_text`) trước bước fuzzy token overlap. | `mcq.py` |
| **R17** | MCQ | `"1.000"` (một nghìn kiểu Việt) bị đọc thành `1.0` → kết quả tính bằng `1` ghi đè sai vào phương án `"1.000"`. | Phân biệt nhóm hàng nghìn rõ ràng (`1.000.000`, `1.250,5`) và chặn auto-override (`return None`) khi gặp dạng mơ hồ 1 dấu chấm + 3 chữ số (`^\d{1,3}\.\d{3}$`). | `mcq.py` |
| **R18** | Service | `calculate_gate` kích hoạt ở bước cuối cùng của vòng lặp (sau `search_again`) làm vứt câu trả lời hợp lệ và tốn thêm 1 LLM call. | Chỉ kích hoạt `calculate_gate` khi còn ít nhất 1 bước phía sau (`step < step_limit - 1`). | `service.py` |
| **R19** | Service / MCQ | Chế độ chọn nhiều (`multiple`) văng `ValueError` khi model trả `"A."`, `"(c)"`, `"a)"`. | Tách hàm dùng chung `normalize_choice_letter` trong `mcq.py` và áp dụng cho `_validate_answer` ở chế độ chọn nhiều. | `mcq.py`, `service.py` |
| **R20** | Benchmark | `scripts/run_mcq_benchmark.py` loại câu lỗi HTTP khỏi mẫu số làm accuracy bị đẹp giả. | Tính accuracy chính thức trên tổng số câu (`len(ordered)`), tính câu `failed` là 0 điểm (in kèm `completed-only` khi có lỗi), mở rộng nhận đáp án `E`. | `scripts/run_mcq_benchmark.py` |
| **R22** | MCQ | Dòng lệnh sau dòng trống cuối đề (`D. bốn\n\nChọn một đáp án.`) bị gộp vào nội dung phương án `D`. | Theo dõi `saw_blank_after_option` trong `parse_mcq_message`: dừng block phương án nếu sau dòng trống là text không phải phương án kế tiếp (vẫn hỗ trợ dòng trống giữa `A–D`). | `mcq.py` |
| **Q1** | Tests / Docs | 5 file `tests/*.test.mjs` cũ fail 5/5 vì import `frontend/` đã bị xóa. | Xóa 5 file `tests/*.test.mjs` cũ và cập nhật 2 dòng lệnh kiểm thử trong `README.md` sang `node tests/chat_ui_explanation.cjs chat_ui/index.html`. | `tests/*.test.mjs` (xóa), `README.md` |

---

## 3. Nhóm 3 — 8 bản vá & tối ưu thực chiến phát hiện khi benchmark live & test UI

| Mã | Thành phần | Vấn đề phát hiện khi chạy thật | Cách khắc phục | File sửa |
| :--- | :--- | :--- | :--- | :--- |
| **A1** | Vision | VLM chọn `action="calculate"` và để `"query": ""` đúng theo prompt → `VisionPlan` raise `ValueError("A retrieval query is required")` gây **100% lỗi HTTP 502** trên `MCQ044`, `MCQ059`, `M404`. | Tự động fallback `self.query = self.question[:512]` khi `action != "clarify"` và `query` rỗng. | `vision.py` |
| **A2** | Calculator | `needs_calculation()` bỏ lọt các câu tính toán tự nhiên như `MCQ053` (*"tăng thêm bao nhiêu"*), `MCQ058` (*"chiều dài dự trữ còn lại"*), `MCQ059` (*"thời gian cần để truyền ... bao nhiêu"*) khiến OCR đi `direct_answer` tự nhẩm sai. | Bổ sung pattern chính xác cao vào `_CALCULATION_PATTERNS` (không bắt nhầm câu tra thông số). | `calculator.py` |
| **A3** | Calculator / Prompts | Model viết so sánh (`time_rounded > 5` ở `MCQ049`) bị lỗi `Compare`, và viết khối `if ...: ... else: ...` ở `MCQ054` lỗi 3 lượt liên tiếp. | Hỗ trợ an toàn `ast.Compare`, biểu thức điều kiện 3 ngôi `ast.IfExp`, format `bool`; thêm thông báo hướng dẫn ternary khi bắt gặp `if ...:` và cập nhật `CALCULATOR_EXPRESSION_RULE`. | `calculator.py`, `prompts.py` |
| **A4** | MCQ / Calculator | `match_numeric_option` chỉ chạy khi `len(values) == 1`, bỏ lọt biểu thức nhiều biến có echo kết quả cuối như `m = 12; n = 20; efficiency = m / n; efficiency` (`MCQ044`). | Thêm cờ `CalculationResult.explicit_final` và cho phép `match_numeric_option` đối chiếu kết quả cuối khi không trùng giá trị trung gian. | `calculator.py`, `mcq.py` |
| **VLM Guard** | Vision | VLM chọn `action="calculate"` vội (0 retrieval) trên câu nhắc Hình/Bảng/tài liệu (`MCQ043`, `MCQ052` Hình 4.4 UART) nên thiếu hằng số trong sách. | Siết prompt `vision_messages` + thêm guard `_REQUIRES_SOURCE_LOOKUP_RE` tự chuyển `calculate → search` khi đề nhắc Hình/Bảng/nguồn/tài liệu (giữ nguyên đường nhanh `calculate` cho bài tự đủ số). | `vision.py` |
| **OCR Dedup** | OCR | Model OCR đôi khi chép dính cả 4 dòng `A. B. C. D.` vào `question` song song với `options`, làm UI hiển thị lặp 2 lần phương án. | Thêm `@model_validator` `strip_duplicated_inline_options` trên `OcrDraft` dùng `parse_mcq_message` cắt sạch `A–E` lặp khỏi `question` và nhắc rõ trong prompt OCR. | `ocr.py` |
| **Top-K 7→8** | Retrieval / Service | Mặc định `top_k=8` chậm hơn và kém hơn `top_k=7` tự mở rộng lên `8` trên 500 câu MCQ (`435/500` vs `441/500`). | Đặt mặc định toàn hệ thống `top_k = 7` (`top_n = 30`) và tự động mở rộng lên `top_k + 1` (`k = 8`) ở mọi lượt `search_again` trong `AgenticChatService`. | `schemas.py`, `vision.py`, `service.py`, `scripts/run_mcq_benchmark.py` |
| **Split `reason`** | Prompts / Service / API | Giữ `reason` ngắn 1 câu giúp VLM đạt kỷ lục (`91–93/100`), còn luồng OCR không dùng `reason` nhanh hơn và chính xác hơn (`88–90/100`, tránh `fallback` ở câu `multiple`). | Thêm cờ `include_reason: bool = False` (và quy tắc đối chiếu đơn vị `calculations` trong prompt MCQ): bật `include_reason=True` riêng cho `/v1/chat/vlm`, giữ `include_reason=False` cho `/v1/chat/agentic` (luồng OCR). | `prompts.py`, `service.py`, `api.py` |

---

## 4. Danh sách file thay đổi trong repo

- **Mã nguồn & cấu hình (11 file sửa):**
  - `packages/modules/agentic_rag/api.py`
  - `packages/modules/agentic_rag/calculator.py`
  - `packages/modules/agentic_rag/mcq.py`
  - `packages/modules/agentic_rag/ocr.py`
  - `packages/modules/agentic_rag/prompts.py`
  - `packages/modules/agentic_rag/schemas.py`
  - `packages/modules/agentic_rag/service.py`
  - `packages/modules/agentic_rag/vision.py`
  - `scripts/run_mcq_benchmark.py`
  - `compose.yaml`
  - `README.md`
- **Kiểm thử (1 file sửa, 2 file mới, 5 file cũ xóa):**
  - Sửa: `tests/agentic_rag/test_api.py`
  - Thêm mới: `tests/agentic_rag/test_review_group1.py`, `tests/agentic_rag/test_review_group2.py`
  - Xóa: `tests/benchmark-view.test.mjs`, `tests/chunk-view.test.mjs`, `tests/frontend.test.mjs`, `tests/graph-view.test.mjs`, `tests/ingestion-view.test.mjs`

---

## 5. Kết quả kiểm thử & Benchmark chốt cuối

- **Unit tests:** **136/136 pytest passed** (`tests/agentic_rag` + `tests/test_chat_ui_proxy.py`), `node tests/chat_ui_explanation.cjs chat_ui/index.html` **PASS**.
- **Bộ 100 câu ảnh `mcq-100.json` (bản chốt cuối — `0 failed`, `0 no-choice`):**
  - **OCR + Agentic:** **88/100 (88,0%)** · `min = 2,39s` · **`p50 = 3,90s`** · **`mean = 4,11s`** · `p95 = 6,25s` · `max = 9,07s` *(mốc cũ: 87/100, p50 7,86s, mean 9,90s)*.
  - **VLM:** **91/100 (91,0%)** · `min = 3,38s` · **`p50 = 4,83s`** · **`mean = 5,04s`** · `p95 = 7,22s` · `max = 9,56s` *(mốc cũ: 82/100, p50 7,57s, mean 9,57s — tăng +9 điểm, 100% câu < 10s)*.
- **Bộ 10 ảnh thật `sample10`:** **10/10 (100%)** cả 2 luồng (`q2`, `q6` kiểm chứng live sạch lặp phương án OCR).
- **Docker:** Đã rebuild và đang chạy ổn định (`ai4life-api-1` `:8020`, `ai4life-chat-ui-1` `:9012`, `ai4life-worker-1` đều `healthy/ready`).
