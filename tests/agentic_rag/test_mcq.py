import asyncio
import json

import pytest

from packages.modules.agentic_rag.calculator import (
    calculate_with_values,
    needs_calculation,
    safe_calculate,
)
from packages.modules.agentic_rag.mcq import (
    extract_selected_option,
    match_numeric_option,
    parse_mcq_message,
    resolve_mcq_input,
)
from packages.modules.agentic_rag.schemas import Question
from packages.modules.agentic_rag.service import AgenticRAG
from packages.modules.retrieval.domain.models import RetrievedPassage


@pytest.mark.parametrize(
    ("question", "expression", "options", "expected"),
    [
        ("Giá trị chính xác bằng bao nhiêu?", "13 * 17", {"A": "220", "B": "221"}, "B"),
        ("Tỉ số bằng bao nhiêu?", "1.5165754", {"A": "1,516575", "B": "1,5165754"}, "B"),
        ("Tính giá trị chính xác.", "result=15165754/10000000; result", {"A": "1,516575", "B": "1,5165754"}, "B"),
        ("Tỉ số bằng bao nhiêu?", "1.5165754", {"A": "1,516575", "B": "1,5"}, None),
        ("Làm tròn đến một chữ số thập phân.", "1.5165754", {"A": "1,5", "B": "1,6"}, "A"),
        ("Tỉ số xấp xỉ bằng bao nhiêu?", "1.5165754", {"A": "1,5", "B": "1,52"}, None),
        ("Tỉ số bằng bao nhiêu?", "1.5", {"A": "1,5", "B": "1,50"}, None),
        ("Thời gian bằng bao nhiêu?", "1.5", {"A": "1,5 s", "B": "1,5 ms"}, None),
        ("Tỉ số bằng bao nhiêu?", "x=3; y=2; ratio=x/y", {"A": "1,5", "B": "2"}, None),
    ],
)
def test_numeric_choice_requires_a_unique_supported_match(question, expression, options, expected):
    assert match_numeric_option(question, options, calculate_with_values(expression)) == expected


def test_propagation_ratio_checks_the_auxiliary_times():
    question = "Tỷ số giữa thời gian lan truyền tín hiệu (TS) và chu kỳ của một bit (TB) bằng bao nhiêu?"
    calculation = calculate_with_values("Ts=600*sqrt(2.3)/300000000; Tb=1/500000; ratio=Ts/Tb")
    options = {"A": "1,5 (nghĩa là TS = 3 μs và TB = 2 μs)", "B": "0,5 (nghĩa là TS = 1 μs và TB = 2 μs)"}
    assert match_numeric_option(question, options, calculation) == "A"
    options["A"] = "1,5 (nghĩa là TS = 1 μs và TB = 2 μs)"
    assert match_numeric_option(question, options, calculation) is None


def _passage(chunk_id: str, text: str) -> RetrievedPassage:
    return RetrievedPassage(
        chunk_id=chunk_id,
        score=0.95,
        text=text,
        heading_path=["Chương 4"],
        source_uri="local://book.md",
        ordinal=1,
        metadata={
            "ingestion_job_id": "job1",
            "source_uri": "local://book.md",
            "pages": [180],
            "content_type": "prose",
            "title": "Test Chunk",
        },
    )


def test_parse_mcq_message_splits_question_and_options():
    msg = (
        "Chiều dài tối đa của cáp AS-i là bao nhiêu?\n"
        "A. 50 mét\n"
        "B. 100 mét\n"
        "C. 150 mét\n"
        "D. 200 mét"
    )
    q, opts = parse_mcq_message(msg)
    assert q == "Chiều dài tối đa của cáp AS-i là bao nhiêu?"
    assert opts == {
        "A": "50 mét",
        "B": "100 mét",
        "C": "150 mét",
        "D": "200 mét",
    }


def test_parse_mcq_message_ignores_plain_question():
    msg = "So sánh RS-485 và RS-422 về khoảng cách truyền."
    q, opts = parse_mcq_message(msg)
    assert q == msg
    assert opts is None


def test_resolve_mcq_input_prefers_explicit_options():
    q, opts = resolve_mcq_input(
        "Câu hỏi gốc?\nA. Nháp 1\nB. Nháp 2",
        {"a": "Thật 1", "b": "Thật 2", "c": "Thật 3", "d": "Thật 4"},
    )
    assert q == "Câu hỏi gốc?"
    assert opts == {"A": "Thật 1", "B": "Thật 2", "C": "Thật 3", "D": "Thật 4"}


def test_extract_selected_option_fallbacks():
    opts = {"A": "x", "B": "y", "C": "z", "D": "w"}
    assert extract_selected_option("b", None, opts) == "B"
    assert extract_selected_option(None, "Đáp án đúng: C. z", opts) == "C"
    assert extract_selected_option(None, "D. w", opts) == "D"


def test_agentic_rag_strips_inline_mcq_for_retrieval_and_passes_options_to_llm():
    seen_queries: list[str] = []
    seen_payloads: list[dict] = []

    async def search(query: str):
        seen_queries.append(query)
        return [_passage("c1", "Chiều dài tổng cộng của cáp truyền AS-i tối đa là 100 mét.")]

    async def expand(anchor):
        raise AssertionError("expand should not be called")

    async def complete(messages):
        seen_payloads.append(json.loads(messages[1]["content"]))
        assert "CHẾ ĐỘ TRẮC NGHIỆM" in messages[0]["content"]
        return json.dumps(
            {
                "reason": "E1 nêu rõ tối đa 100 mét -> khớp B",
                "action": "answer",
                "selected_option": "B",
                "answer": "B. 100 mét",
                "evidence_ids": ["E1"],
            }
        )

    inline_msg = (
        "Chiều dài tối đa của cáp AS-i là bao nhiêu?\n"
        "A. 50 mét\n"
        "B. 100 mét\n"
        "C. 150 mét\n"
        "D. 200 mét"
    )
    res = asyncio.run(
        AgenticRAG(search=search, expand=expand, complete=complete).answer(
            Question(question=inline_msg)
        )
    )
    assert seen_queries == ["Chiều dài tối đa của cáp AS-i là bao nhiêu?"]
    assert "options" in seen_payloads[0]
    assert seen_payloads[0]["options"]["B"] == "100 mét"
    assert res["selected_option"] == "B"
    assert res["llm_calls"] == 1


def test_agentic_rag_preserves_unanswerable_mcq_selection_with_empty_evidence():
    answer = {
        "selected_option": "C",
        "answer": "C. Tài liệu không đề cập thông tin về CAN FD.",
        "evidence_ids": [],
    }
    replies = iter([
        {"action": "answer", **answer},
        {"action": "search_again", "query": "CAN FD kích thước dữ liệu tối đa"},
        answer,
    ])
    async def search(query: str):
        return [_passage("c1", "Khung dữ liệu CAN chuẩn mang 0 tới 8 byte.")]

    async def expand(anchor):
        return []

    async def complete(messages):
        return json.dumps(next(replies))

    res = asyncio.run(
        AgenticRAG(search=search, expand=expand, complete=complete).answer(
            Question(
                question="CAN FD cho phép tối đa bao nhiêu byte?",
                options={
                    "A": "64 byte",
                    "B": "32 byte",
                    "C": "Tài liệu không đề cập thông tin về CAN FD.",
                    "D": "8 byte",
                },
            )
        )
    )
    assert res["selected_option"] == "C"
    assert res["citations"] == []
    assert res["answer"] == "C"
    assert res["agentic_branch"] == "search_again"


def test_crc_mod2_and_calculation_gate():
    assert safe_calculate("crc_mod2('100100', '1011')") == "remainder=101, transmitted=100100101"
    assert safe_calculate("crc_mod2('1001 00', '10 11')") == "remainder=101, transmitted=100100101"
    assert needs_calculation("Tính CRC với đa thức phát G = 1011 cho I = 100100") is True
    assert needs_calculation("CRC dùng để làm gì trong mạng công nghiệp?") is False


def test_extract_selected_option_unanswerable_and_overlap_fallback():
    opts = {
        "A": "Tốc độ 100 Mbit/s",
        "B": "Tốc độ 10 Mbit/s",
        "C": "Tài liệu không đề cập thông tin này.",
        "D": "Tốc độ 1 Gbit/s",
    }
    assert (
        extract_selected_option(
            None,
            "Không có thông tin trong knowledge base để trả lời câu hỏi này.",
            opts,
        )
        == "C"
    )
    opts2 = {
        "A": "Chỉ nối chéo TxD và RxD, cần tổng 3 dây.",
        "B": "Nối thẳng toàn bộ 9 dây.",
        "C": "RTS-CTS nối ngắn, DTR-DSR nối chéo; cần thêm 4 dây (tổng 5 dây).",
        "D": "Không dùng đường bắt tay nào.",
    }
    assert (
        extract_selected_option(
            None,
            "RTS-CTS nối ngắn, DTR-DSR nối chéo; cần thêm 4 dây (tổng 5 dây).",
            opts2,
        )
        == "C"
    )


def test_passes_options_and_triggers_layer3_only_after_layer1_and_2():
    normal_calls = 0
    thinking_calls = 0
    seen_has_options: list[bool] = []

    async def search(query: str):
        return [_passage("c1", "Đa thức phát G = 1011, thông tin nguồn I = 100100.")]

    async def expand(anchor):
        return []

    async def complete(messages):
        nonlocal normal_calls
        normal_calls += 1
        payload = json.loads(messages[1]["content"])
        seen_has_options.append("options" in payload)
        if normal_calls == 1:
            # First turn: tries to answer without calling calculate -> intercepted by Layer 2 gate
            return json.dumps(
                {"action": "answer", "answer": "100100111", "evidence_ids": ["E1"]}
            )
        # Final turn after calculation succeeded
        return json.dumps(
            {
                "selected_option": "B",
                "answer": "B. 100100101",
                "evidence_ids": ["E1"],
            }
        )

    async def complete_thinking(messages):
        nonlocal thinking_calls
        thinking_calls += 1
        payload = json.loads(messages[1]["content"])
        assert '"reason"' not in payload["previous_actions"][0]["note"]
        seen_has_options.append("options" in payload)
        return json.dumps(
            {
                "reason": "Gọi crc_mod2 tính chính xác",
                "action": "calculate",
                "expression": "crc_mod2('100100', '1011')",
            }
        )

    res = asyncio.run(
        AgenticRAG(
            search=search,
            expand=expand,
            complete=complete,
            complete_thinking=complete_thinking,
        ).answer(
            Question(
                question="Tính CRC với đa thức phát G = 1011 cho thông tin nguồn I = 100100",
                options={"A": "100100111", "B": "100100101", "C": "100100110", "D": "100100001"},
            )
        )
    )
    assert thinking_calls == 1
    assert normal_calls == 2
    assert seen_has_options == [True, True, True]
    assert res["selected_option"] == "B"
    assert res["answer"] == "B"
