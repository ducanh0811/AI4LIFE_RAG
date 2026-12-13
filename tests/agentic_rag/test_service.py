import asyncio
import json

import pytest

from packages.modules.agentic_rag.schemas import Question
from packages.modules.agentic_rag.service import AgenticChatService, AgenticRAG
from packages.modules.benchmark.case_runner import BenchmarkCaseRunner
from packages.modules.benchmark.domain import BenchmarkRunConfig
from packages.modules.chat.context import NO_INFORMATION
from packages.modules.retrieval.domain.models import RetrievedPassage
from tests.benchmark.test_evidence import make_case


def _passage(chunk_id: str, text: str, *, ordinal: int = 1, pages: list[int] | None = None):
    return RetrievedPassage(
        chunk_id=chunk_id,
        score=0.9,
        text=text,
        heading_path=["Chương 2"],
        source_uri="local://book.md",
        ordinal=ordinal,
        metadata={
            "ingestion_job_id": "job1",
            "source_uri": "local://book.md",
            "pages": pages or [31],
            "content_type": "prose",
            "title": f"Title {chunk_id}",
            "start_offset": 16,
            "end_offset": 16 + len(text),
        },
    )


def test_fast_path_answer_uses_single_llm_call():
    calls = 0

    async def search(query):
        return [_passage("c1", "Mã hóa đường truyền đồng nghĩa với mã hóa bit.", pages=[31, 32])]

    async def expand(anchor):
        raise AssertionError("expand should not be called")

    async def complete(messages):
        nonlocal calls
        calls += 1
        return json.dumps(
            {"action": "answer", "answer": "Đồng nghĩa với mã hóa bit.", "evidence_ids": ["E1"]}
        )

    result = asyncio.run(
        AgenticRAG(search=search, expand=expand, complete=complete).answer(
            Question(question="Mã hóa đường truyền đồng nghĩa với gì?")
        )
    )
    assert calls == 1
    assert result["answer"] == "Đồng nghĩa với mã hóa bit."
    assert result["used_retrieval"] is True
    assert result["citations"][0]["pages"] == [31, 32]
    assert result["evidence"][0]["pdf_page"] == 31


def test_zero_initial_chunks_still_enters_decision_for_search_again():
    queries = []
    responses = iter(
        [
            json.dumps({"action": "search_again", "query": "PROFIBUS-DP"}),
            json.dumps(
                {
                    "action": "answer",
                    "answer": "PROFIBUS-DP dùng cho giao tiếp tốc độ cao.",
                    "evidence_ids": ["E1"],
                }
            ),
        ]
    )

    async def search(query):
        queries.append(query)
        if len(queries) == 1:
            return []
        return [_passage("c1", "PROFIBUS-DP dùng cho giao tiếp tốc độ cao.", pages=[105])]

    async def expand(anchor):
        return []

    async def complete(messages):
        return next(responses)

    result = asyncio.run(
        AgenticRAG(search=search, expand=expand, complete=complete).answer(
            Question(question="Giao thức DP là gì?")
        )
    )
    assert queries == ["Giao thức DP là gì?", "PROFIBUS-DP"]
    assert result["answer"] == "PROFIBUS-DP dùng cho giao tiếp tốc độ cao."


def test_two_steps_search_again_then_expand_preserves_reading_order():
    captured_turns = []
    responses = iter(
        [
            json.dumps({"action": "search_again", "query": "mạng CAN CSMA/CR"}),
            json.dumps({"action": "expand", "chunk_id": "E2"}),
            json.dumps(
                {
                    "answer": "PROFIBUS dùng Token Passing; CAN dùng CSMA/CR.",
                    "evidence_ids": ["E1", "E2", "E3", "E4"],
                }
            ),
        ]
    )

    async def search(query):
        if query == "So sánh PROFIBUS và CAN":
            return [_passage("c10", "PROFIBUS dùng Token Passing.", ordinal=10, pages=[100])]
        return [_passage("c22", "Mạng CAN dùng CSMA/CR (Hình 4.2).", ordinal=22, pages=[140])]

    async def expand(anchor):
        return [
            _passage("c20", "Prev 2", ordinal=20, pages=[139]),
            _passage("c21", "Prev 1", ordinal=21, pages=[139]),
            _passage("c23", "Next 1 (Hình 4.2)", ordinal=23, pages=[141]),
        ]

    async def complete(messages):
        captured_turns.append(json.loads(messages[1]["content"]))
        return next(responses)

    result = asyncio.run(
        AgenticRAG(search=search, expand=expand, complete=complete, max_steps=2).answer(
            Question(question="So sánh PROFIBUS và CAN")
        )
    )
    assert len(result["followups"]) == 2
    assert result["followups"][0]["action"] == "search_again"
    assert result["followups"][1] == {"action": "expand", "chunk_id": "c22", "status": "ok"}
    # Final turn evidence starts with ordered expanded cluster: c20 -> c21 -> c22 -> c23.
    final_texts = [item["text"] for item in captured_turns[2]["evidence"]]
    assert final_texts[:4] == ["Prev 2", "Prev 1", "Mạng CAN dùng CSMA/CR (Hình 4.2).", "Next 1 (Hình 4.2)"]


def test_empty_evidence_normalizes_to_canonical_no_information():
    replies = iter([
        {"action": "answer", "answer": "Tôi không biết.", "evidence_ids": []},
        {"action": "search_again", "query": "giá PLC năm 2026"},
        {"answer": "Tôi không biết.", "evidence_ids": []},
    ])
    async def search(query):
        return [_passage("c1", "Thông tin không liên quan.")]

    async def expand(anchor):
        return []

    async def complete(messages):
        return json.dumps(next(replies))

    result = asyncio.run(
        AgenticRAG(search=search, expand=expand, complete=complete).answer(
            Question(question="Giá PLC năm 2026?")
        )
    )
    assert result["answer"] == NO_INFORMATION
    assert result["citations"] == []
    assert result["used_retrieval"] is False
    assert result["agentic_branch"] == "search_again"


@pytest.mark.parametrize(
    ("decision", "expected"),
    [
        ({"action": "expand", "chunk_id": "E1"}, "expand"),
        ({"action": "search_again", "query": "Hình 1.2 bốn cấp mạng"}, "rewrite"),
        ({"action": "answer", "answer": NO_INFORMATION}, "widen"),
    ],
)
def test_cau_1_early_abstention_triggers_one_retrieval(decision, expected):
    question = Question(
        question="Trong mô hình phân cấp chức năng, thứ tự các cấp mạng đi từ dưới lên trên là gì?",
        options={"A": "Bus trường → Bus hệ thống → Mạng xí nghiệp → Mạng công ty", "B": "Thứ tự ngược lại"},
    )
    events = []
    replies = iter([
        {"action": "answer", "answer": NO_INFORMATION},
        decision,
        {"answer": "A. Bus trường → Bus hệ thống → Mạng xí nghiệp → Mạng công ty",
         "selected_option": "A", "evidence_ids": ["E1"]},
    ])
    source = _passage("c2", question.options["A"], ordinal=2)

    async def search(query):
        if query == question.question:
            return [_passage("c1", "Hình 1.2 mô tả các cấp mạng.")]
        events.append("rewrite")
        return [source]

    async def expand(anchor):
        assert anchor.chunk_id == "c1"
        events.append("expand")
        return [source]

    async def wider_search(query):
        assert query == question.question
        events.append("widen")
        return [source]

    async def complete(messages):
        reply = next(replies)
        if reply is decision:
            assert "Ở lượt này chỉ được chọn một công cụ" in messages[0]["content"]
        return json.dumps(reply)

    result = asyncio.run(AgenticRAG(
        search=search, expand=expand, complete=complete, wider_search=wider_search,
    ).answer(question))
    assert events == [expected]
    assert result["selected_option"] == "A"
    assert result["llm_calls"] == 3
    assert len(result["followups"]) == 1


def test_final_answer_self_corrects_once_on_invalid_evidence_id():
    responses = iter(
        [
            "invalid-json-decision",
            json.dumps({"answer": "Bịa nguồn", "evidence_ids": ["E99"]}),
            json.dumps({"answer": "Đã sửa đúng nguồn.", "evidence_ids": ["E1"]}),
        ]
    )

    async def search(query):
        return [_passage("c1", "Dữ kiện thật.")]

    async def expand(anchor):
        return []

    async def complete(messages):
        return next(responses)

    result = asyncio.run(
        AgenticRAG(search=search, expand=expand, complete=complete).answer(
            Question(question="Hỏi gì?")
        )
    )
    assert result["answer"] == "Đã sửa đúng nguồn."
    assert result["evidence"][0]["chunk_id"] == "c1"


def test_agentic_chat_service_integrates_with_benchmark_case_runner():
    source = "<!-- page 1 -->\nThông tin có ý nghĩa."
    case = make_case(answer="GOLD", key_facts=["Thông tin có ý nghĩa"])

    class FakeRetriever:
        async def retrieve(self, **kwargs):
            return [_passage("c1", "Thông tin có ý nghĩa.", ordinal=1, pages=[1])]

    async def expand(anchor):
        return []

    async def complete(messages):
        return json.dumps(
            {"action": "answer", "answer": "Thông tin có ý nghĩa.", "evidence_ids": ["E1"]}
        )

    chat = AgenticChatService(retriever=FakeRetriever(), expand=expand, complete=complete)
    runner = BenchmarkCaseRunner(retriever=FakeRetriever(), chat=chat, source_text=source)
    result = asyncio.run(
        runner.run(
            case,
            BenchmarkRunConfig(
                dataset_id="ds",
                mode="qa",
                judge_enabled=False,
                retrieval={"mode": "hybrid", "top_k": 8, "top_n": 30},
            ),
        )
    )
    assert result.state == "completed"
    assert result.answer == "Thông tin có ý nghĩa."
    assert len(result.supplied_context) == 1
    assert result.agentic["llm_calls"] == 1
    assert result.agentic["branch"] == "direct_answer"


def test_calculate_tool_step_passes_exact_result_to_answer_turn():
    captured_turns = []
    responses = iter(
        [
            json.dumps(
                {
                    "reason": "C = B * log2(1 + S/N), B=3000, S/N=30dB=10**(30/10)",
                    "action": "calculate",
                    "expression": "3000 * log2(1 + 10**(30/10))",
                }
            ),
            json.dumps(
                {
                    "reason": "Đã có kết quả từ máy tính.",
                    "action": "answer",
                    "answer": "C = 3000 * log2(1 + 1000) ≈ 29901.68 bit/s.",
                    "evidence_ids": ["E1"],
                }
            ),
        ]
    )

    async def search(query):
        return [_passage("c1", "Định lý Shannon: C = B * log2(1 + S/N).")]

    async def expand(anchor):
        raise AssertionError("expand should not be called")

    async def complete(messages):
        captured_turns.append(json.loads(messages[1]["content"]))
        return next(responses)

    result = asyncio.run(
        AgenticRAG(search=search, expand=expand, complete=complete, max_steps=2).answer(
            Question(question="Tính dung lượng kênh C với B=3000 Hz, S/N=30 dB")
        )
    )
    assert result["llm_calls"] == 2
    assert result["agentic_branch"] == "calculate"
    assert result["followups"][0]["action"] == "calculate"
    assert result["followups"][0]["status"] == "ok"
    assert result["followups"][0]["result"].startswith("29901.67")
    assert captured_turns[1]["calculations"] == [
        {"expression": "3000 * log2(1 + 10**(30/10))", "result": result["followups"][0]["result"]}
    ]


def test_search_then_calculate_passes_calculations_to_final_answer():
    captured_turns = []
    responses = iter(
        [
            json.dumps({"reason": "Thiếu HDLC", "action": "search_again", "query": "HDLC byte"}),
            json.dumps(
                {"reason": "Tổng 5 + 6 + 6", "action": "calculate", "expression": "5 + 6 + 6"}
            ),
            json.dumps({"answer": "Tổng cộng 17 byte.", "evidence_ids": ["E1", "E2"]}),
        ]
    )

    async def search(query):
        if query == "HDLC byte":
            return [_passage("c2", "HDLC có header 6 byte.", ordinal=2)]
        return [_passage("c1", "LLC 5 byte và MAC 6 byte.", ordinal=1)]

    async def expand(anchor):
        return []

    async def complete(messages):
        captured_turns.append(json.loads(messages[1]["content"]))
        return next(responses)

    result = asyncio.run(
        AgenticRAG(search=search, expand=expand, complete=complete, max_steps=2).answer(
            Question(question="Tổng số byte của LLC, MAC và HDLC?")
        )
    )
    assert result["llm_calls"] == 3
    assert result["agentic_branch"] == "search_again+calculate"
    assert captured_turns[2]["calculations"] == [{"expression": "5 + 6 + 6", "result": "17"}]
    assert result["answer"] == "Tổng cộng 17 byte."


def test_calculation_gate_intercepts_direct_answer_and_enforces_calculate():
    captured_turns = []
    responses = iter(
        [
            # Step 1: model tries to skip calculate on a hex question
            json.dumps(
                {
                    "reason": "Tự nhẩm hex",
                    "action": "answer",
                    "answer": "0x999",
                    "evidence_ids": ["E1"],
                }
            ),
            # Step 2: after gate reminder, model calls calculate
            json.dumps(
                {
                    "reason": "Đổi nhị phân sang hex",
                    "action": "calculate",
                    "expression": "to_hex(int('1 0 1 0 1100', 2))",
                }
            ),
            # FinalAnswer uses verified calculation result
            json.dumps({"answer": "Mã hex là AC.", "evidence_ids": ["E1"]}),
        ]
    )

    async def search(query):
        return [_passage("c1", "Chuỗi bit là 1 0 1 0 1100.")]

    async def expand(anchor):
        return []

    async def complete(messages):
        captured_turns.append(json.loads(messages[1]["content"]))
        return next(responses)

    result = asyncio.run(
        AgenticRAG(search=search, expand=expand, complete=complete, max_steps=2).answer(
            Question(question="Mã căn cước này là bao nhiêu (hex)?")
        )
    )
    assert result["llm_calls"] == 3
    assert result["agentic_branch"] == "calculate"
    assert captured_turns[1]["previous_actions"][0]["action"] == "calculate_gate"
    assert '"reason"' not in captured_turns[1]["previous_actions"][0]["note"]
    assert captured_turns[2]["calculations"] == [
        {"expression": "to_hex(int('1 0 1 0 1100', 2))", "result": "AC"}
    ]
    assert result["answer"] == "Mã hex là AC."


def test_thinking_output_limit_falls_back_to_fast_complete():
    from packages.modules.chat.model import ChatOutputLimitError

    calls: list[str] = []

    class FakeRetriever:
        async def retrieve(self, **kwargs):
            return [_passage("c1", "RS-485 dùng truyền vi sai.")]

    async def expand(anchor):
        return []

    async def complete_fast(messages):
        calls.append("fast")
        return json.dumps({"answer": "RS-485 dùng truyền vi sai.", "evidence_ids": ["E1"]})

    async def complete_thinking(messages):
        calls.append("thinking")
        raise ChatOutputLimitError("output limit")

    chat = AgenticChatService(
        retriever=FakeRetriever(),
        expand=expand,
        complete=complete_fast,
        complete_thinking=complete_thinking,
    )
    res = asyncio.run(chat.answer(message="RS-485 truyền gì?", thinking=True))
    assert calls == ["thinking", "fast"]
    assert res["answer"] == "RS-485 dùng truyền vi sai."


def test_negative_limits_rejected():
    async def noop(*args, **kwargs):
        return []

    with pytest.raises(ValueError, match="max_steps"):
        AgenticRAG(search=noop, expand=noop, complete=noop, max_steps=-1)
    with pytest.raises(ValueError, match="final_answer_retries"):
        AgenticRAG(search=noop, expand=noop, complete=noop, final_answer_retries=-1)
