"""Regression tests for Group 2 fixes from docs/REVIEW.md.

Covers: R04, R07, R16, R17, R18, R19, R20, R22, Q1.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import pytest

from packages.modules.agentic_rag.calculator import (
    CalculationError,
    calculate_with_values,
    needs_calculation,
    safe_calculate,
)
from packages.modules.agentic_rag.mcq import (
    extract_selected_option,
    match_numeric_option,
    parse_mcq_message,
)
from packages.modules.agentic_rag.schemas import Question
from packages.modules.agentic_rag.service import AgenticRAG
from packages.modules.agentic_rag.vision import VisionPlan
from packages.modules.retrieval.domain.models import RetrievedPassage


def _passage(chunk_id: str, text: str) -> RetrievedPassage:
    return RetrievedPassage(chunk_id=chunk_id, score=1.0, text=text, heading_path=[])


# --- R04: Calculator rejects nested power chains quickly ---


def test_r04_calculator_rejects_huge_nested_power_chain_quickly():
    started = perf_counter()
    with pytest.raises(CalculationError, match="safety limit"):
        safe_calculate("((((9**9)**9)**9))")
    elapsed = perf_counter() - started
    assert elapsed < 0.1, f"power chain took too long: {elapsed:.3f}s"

    with pytest.raises(CalculationError, match="safety limit"):
        safe_calculate("(((2**10)**10)**10)")

    # Realistic technical calculations remain allowed.
    assert safe_calculate("2**10") == "1024"
    assert safe_calculate("2**32") == "4294967296"
    assert safe_calculate("10.0**100") == "1e+100"


# --- R07: Explicit Vietnamese choice phrasings ---


@pytest.mark.parametrize(
    "answer_text",
    [
        "Đáp án là B",
        "Đáp án đúng là B.",
        "Đáp án chính xác là B",
        "Chọn phương án B",
        "Chọn đáp án B",
        "Phương án đúng là B",
        "Answer is B",
    ],
)
def test_r07_extracts_vietnamese_explicit_choice_phrasings(answer_text):
    options = {"A": "10 m", "B": "100 m", "C": "1000 m", "D": "1200 m"}
    assert extract_selected_option(None, answer_text, options) == "B"


def test_r07_does_not_false_match_lowercase_article_in_english():
    options = {"A": "RS-485", "B": "RS-232"}
    assert extract_selected_option(None, "Answer is a bus protocol.", options) is None


# --- R16: Exact normalized text match for short/numeric options ---


def test_r16_exact_option_text_matches_short_and_numeric_options():
    assert (
        extract_selected_option(None, "1,5 Mbit/s", {"A": "9,6 Mbit/s", "B": "1,5 Mbit/s"})
        == "B"
    )
    assert extract_selected_option(None, "4 dây", {"A": "2 dây", "B": "4 dây"}) == "B"
    assert extract_selected_option(None, "4 dây.", {"A": "2 dây", "B": "4 dây"}) == "B"


# --- R17: 1.000 (Vietnamese thousands) must not be read as 1.0 ---


def test_r17_ambiguous_vietnamese_thousands_not_overridden_as_decimal():
    calc_one = calculate_with_values("1")
    assert match_numeric_option("Giá trị bằng bao nhiêu?", {"A": "1.000", "B": "2.000"}, calc_one) is None
    assert match_numeric_option("Giá trị bằng bao nhiêu?", {"A": "1.000", "B": "10"}, calc_one) is None
    # Unambiguous multi-group thousands (1.000.000) still matches 1000000.
    calc_million = calculate_with_values("1000 * 1000")
    assert (
        match_numeric_option(
            "Giá trị chính xác bằng bao nhiêu?",
            {"A": "1.000.000", "B": "2.000.000"},
            calc_million,
        )
        == "A"
    )


# --- R18: Calculation gate must not discard valid answer on final loop step ---


def test_r18_calculation_gate_does_not_discard_valid_answer_on_last_step():
    replies = iter([
        # Step 0: search_again
        json.dumps({"action": "search_again", "query": "UART 9600 bps 11 bit"}),
        # Step 1 (last step of max_steps=2): model directly returns a valid grounded answer
        json.dumps({"action": "answer", "answer": "872,73 ký tự/s", "evidence_ids": ["E1"]}),
    ])
    calls = 0

    async def search(query: str):
        return [_passage("c1", "Ở 9600 bit/s mỗi giây truyền được 872,73 ký tự.")]

    async def expand(anchor):
        return []

    async def complete(messages):
        nonlocal calls
        calls += 1
        return next(replies)

    result = asyncio.run(
        AgenticRAG(search=search, expand=expand, complete=complete, max_steps=2).answer(
            Question(question="Ở 9600 bit/s mỗi giây truyền được bao nhiêu ký tự?")
        )
    )
    assert calls == 2
    assert result["llm_calls"] == 2
    assert result["answer"] == "872,73 ký tự/s"
    assert result["agentic_branch"] == "search_again"


# --- R19: Multiple-choice accepts punctuated letters like "A." or "(B)" ---


def test_r19_multiple_choice_normalizes_punctuated_option_letters():
    replies = iter([
        json.dumps({
            "action": "answer",
            "answer": "A, C",
            "selected_options": ["A.", "(c)", " a) "],
            "evidence_ids": ["E1"],
        })
    ])

    async def search(query: str):
        return [_passage("c1", "PROFIBUS và CAN đều là bus trường.")]

    async def expand(anchor):
        return []

    async def complete(messages):
        return next(replies)

    result = asyncio.run(
        AgenticRAG(search=search, expand=expand, complete=complete, max_steps=2).answer(
            Question(
                question="Chọn các bus trường:",
                options={"A": "PROFIBUS", "B": "HTTP", "C": "CAN"},
                answer_mode="multiple",
            )
        )
    )
    assert result["selected_options"] == ["A", "C"]
    assert result["answer"] == "A, C"
    assert result["llm_calls"] == 1


# --- R22: Trailing instruction after blank line does not merge into last option ---


def test_r22_parse_mcq_message_does_not_merge_trailing_instruction_after_blank_line():
    msg = (
        "Số dây chuẩn của RS-422 là bao nhiêu?\n"
        "A. một\n"
        "B. hai\n"
        "C. ba\n"
        "D. bốn\n\n"
        "Chọn một đáp án."
    )
    q, opts = parse_mcq_message(msg)
    assert q == "Số dây chuẩn của RS-422 là bao nhiêu?"
    assert opts == {"A": "một", "B": "hai", "C": "ba", "D": "bốn"}

    # Blank lines BETWEEN options A, B, C, D remain supported.
    spaced = "Câu hỏi?\nA. một\n\nB. hai\n\nC. ba\n\nD. bốn\n\nChỉ trả chữ cái."
    q2, opts2 = parse_mcq_message(spaced)
    assert q2 == "Câu hỏi?"
    assert opts2 == {"A": "một", "B": "hai", "C": "ba", "D": "bốn"}


# --- R20: run_mcq_benchmark.py includes failed cases in denominator ---


def test_r20_mcq_benchmark_summary_counts_failed_cases_in_denominator(capsys):
    script_path = Path("scripts/run_mcq_benchmark.py")
    spec = importlib.util.spec_from_file_location("run_mcq_benchmark_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ordered = [
        {
            "id": "Q1",
            "difficulty": "easy",
            "type": "fact",
            "needs_image": False,
            "state": "completed",
            "correct": 1,
            "total_ms": 100.0,
        },
        {
            "id": "Q2",
            "difficulty": "easy",
            "type": "fact",
            "needs_image": False,
            "state": "failed",
            "correct": None,
            "error": "HTTP 502",
        },
    ]
    mod.print_summary(ordered)
    out = capsys.readouterr().out
    assert "Accuracy: 1/2 (50.00%)" in out
    assert "completed-only: 1/1 (100.00%)" in out
    assert "failed=1" in out


# --- Q1: Stale frontend *.test.mjs files are removed ---


def test_q1_stale_frontend_mjs_tests_removed():
    stale = list(Path("tests").glob("*.test.mjs"))
    assert stale == []


# --- A1-A4: Fixes from fresh mcq-100 failure analysis ---


def test_a1_vision_plan_allows_empty_query_and_falls_back_to_question():
    raw = json.dumps({
        "action": "calculate",
        "question": "Tính hiệu suất m/n với m = 12 và n = 20.",
        "options": ["A. 0,40", "B. 0,50", "C. 0,75", "D. 0,60"],
        "answer_mode": "single",
        "query": "",
        "expression": "m = 12; n = 20; efficiency = m / n; efficiency",
    })
    plan = VisionPlan.model_validate_json(raw, strict=True)
    assert plan.action == "calculate"
    assert plan.query == "Tính hiệu suất m/n với m = 12 và n = 20."
    assert plan.options == {"A": "0,40", "B": "0,50", "C": "0,75", "D": "0,60"}


def test_a2_needs_calculation_catches_delta_remaining_and_transmission_time():
    assert needs_calculation("thời gian chu kỳ bus tăng thêm bao nhiêu so với trường hợp không lỗi?") is True
    assert needs_calculation("Chiều dài dự trữ còn lại so với cự ly tối đa 1200 m là bao nhiêu?") is True
    assert needs_calculation("Hỏi thời gian cần để truyền một khối dữ liệu 500 byte là bao nhiêu?") is True
    # Keep spec/table lookups false
    assert needs_calculation("RS-422 truyền được xa tối đa bao nhiêu mét?") is False


def test_a3_calculator_supports_compare_and_ternary_and_guides_block_if():
    res = safe_calculate("time = 31 * 0.12 + 0.5; time_rounded = round(time, 1); exceeds = time_rounded > 5; time_rounded, exceeds")
    assert res == "time=4.22; time_rounded=4.2; exceeds=False; [4.2, False]"
    assert safe_calculate("n = 3; p = 1 if n % 2 != 0 else 0; total = n + p; total") == "n=3; p=1; total=4; 4"
    with pytest.raises(CalculationError, match="ternary 'a if cond else b'"):
        safe_calculate("n = 3; if n % 2 != 0: p = 1; else: p = 0")


def test_a4_match_numeric_option_uses_explicit_final_echo_for_multi_step_calc():
    calc = calculate_with_values("m = 12; n = 20; efficiency = m / n; efficiency")
    assert calc.explicit_final is True
    assert (
        match_numeric_option(
            "Tính hiệu suất (làm tròn đến 0,01).",
            {"A": "0,40", "B": "0,50", "C": "0,75", "D": "0,60"},
            calc,
        )
        == "D"
    )
    # Without explicit echo (or if an intermediate matches an option), stay conservative.
    calc_no_echo = calculate_with_values("x = 3; y = 2; ratio = x / y")
    assert match_numeric_option("Tỉ số bằng bao nhiêu?", {"A": "1,5", "B": "2"}, calc_no_echo) is None


def test_vlm_source_lookup_guard_demotes_calculate_when_referencing_figure_or_source():
    for q in (
        "Theo mô tả Hình 4.4, thời gian gửi một ký tự UART là bao nhiêu?",
        "Nguồn nêu thời gian hồi phục tối đa là 31 thời gian bit.",
        "Dùng khoảng lặng tối thiểu từ tài liệu để tính tổng thời gian.",
    ):
        plan = VisionPlan.model_validate_json(
            json.dumps({
                "action": "calculate",
                "question": q,
                "options": {"A": "3 µs", "B": "11 µs"},
                "query": "",
                "expression": "1 + 1 + 1",
            }),
            strict=True,
        )
        assert plan.action == "search"
        assert plan.query == q[:512]

    # Pure self-contained math stays fast calculate.
    pure = VisionPlan.model_validate_json(
        json.dumps({
            "action": "calculate",
            "question": "Fast Ethernet 100 Mbit/s truyền 500 byte mất bao lâu?",
            "options": {"A": "4 µs", "B": "40 µs"},
            "query": "",
            "expression": "500 * 8 / 100e6 * 1e6",
        }),
        strict=True,
    )
    assert pure.action == "calculate"


def test_split_decision_reason_flag_and_ocr_inline_dedup():
    from packages.modules.agentic_rag.context import pack_context
    from packages.modules.agentic_rag.ocr import OcrDraft
    from packages.modules.agentic_rag.prompts import build_decision_messages
    from packages.modules.agentic_rag.service import AgenticChatService

    ctx = pack_context([], budget=24000)
    no_reason = build_decision_messages("Câu hỏi?", ctx, options={"A": "1", "B": "2"})[0]["content"]
    with_reason = build_decision_messages(
        "Câu hỏi?", ctx, options={"A": "1", "B": "2"}, include_reason=True
    )[0]["content"]
    assert "KHÔNG sinh trường `reason`" in no_reason
    assert "trường `reason` ĐẦU TIÊN" in with_reason

    draft = OcrDraft.model_validate_json(
        json.dumps({
            "question": "Trong kiến trúc TCP/IP, giao thức nào thuộc lớp ứng dụng?\nA. FTP\nB. SMTP\nC. SNMP\nD. ARP",
            "options": {"A": "FTP", "B": "SMTP", "C": "SNMP", "D": "ARP"},
            "answer_mode": "multiple",
        })
    )
    assert draft.question == "Trong kiến trúc TCP/IP, giao thức nào thuộc lớp ứng dụng?"
    assert draft.options == {"A": "FTP", "B": "SMTP", "C": "SNMP", "D": "ARP"}

    # Verify default top_k=7 expands to top_k=8 on search_again.
    seen_k: list[int] = []

    class FakeRetriever:
        async def retrieve(self, *, message, top_k, top_n, mode):
            seen_k.append(top_k)
            return [_passage("c1", "PROFIBUS-DP đạt tối đa 12 Mbps.")]

    replies = iter([
        json.dumps({"action": "search_again", "query": "PROFIBUS tốc độ"}),
        json.dumps({"action": "answer", "answer": "12 Mbps", "evidence_ids": ["E1"]}),
    ])

    async def complete(messages):
        return next(replies)

    async def expand(anchor):
        return []

    svc = AgenticChatService(retriever=FakeRetriever(), expand=expand, complete=complete)
    res = asyncio.run(svc.answer(message="Tốc độ PROFIBUS?"))
    assert res["answer"] == "12 Mbps"
    assert seen_k == [7, 8]
