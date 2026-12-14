"""Regression tests for Group 1 high-priority fixes from docs/REVIEW.md.

Covers: R05, R10, R11, R12, R13, R23, R24, R26, R27, R28, R30.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import pytest

from packages.modules.agentic_rag.api import router as agentic_rag_router
from packages.modules.agentic_rag.calculator import CalculationError, safe_calculate
from packages.modules.agentic_rag.ocr import OcrDraft
from packages.modules.agentic_rag.prompts import build_decision_messages, build_final_messages
from packages.modules.agentic_rag.schemas import Question
from packages.modules.agentic_rag.service import AgenticRAG, _strip_evidence_id_mentions
from packages.modules.agentic_rag.vision import VisionPlan
from packages.modules.agentic_rag.context import pack_context
from packages.modules.chat.model import ChatOutputLimitError
from packages.modules.retrieval.domain.models import RetrievedPassage
from packages.observability import TelemetryStore


def _passage(chunk_id: str, text: str) -> RetrievedPassage:
    return RetrievedPassage(chunk_id=chunk_id, score=1.0, text=text, heading_path=[])


# --- R26, R27, R10, R11: OCR, Vision & API fixes ---


def test_r26_vision_and_ocr_accept_null_options():
    vision_raw = json.dumps({
        "question": "Modbus TCP sử dụng cổng nào?",
        "options": None,
        "action": "search",
        "query": "Modbus TCP port",
    })
    plan = VisionPlan.model_validate_json(vision_raw, strict=True)
    assert plan.options == {}

    ocr_raw = json.dumps({
        "question": "Modbus TCP sử dụng cổng nào?",
        "options": None,
    })
    draft = OcrDraft.model_validate_json(ocr_raw, strict=True)
    assert draft.options == {}


def test_r27_ocr_and_vision_normalize_lowercase_and_punctuated_option_labels():
    raw = json.dumps({
        "question": "Chọn giao thức đúng:",
        "options": {"a)": "a) PROFIBUS", "b)": "b) Modbus", "(c)": "CAN", "D.": "D. HART"},
    })
    draft = OcrDraft.model_validate_json(raw, strict=True)
    assert draft.options == {"A": "PROFIBUS", "B": "Modbus", "C": "CAN", "D": "HART"}

    vision_raw = json.dumps({
        "question": "Chọn giao thức đúng:",
        "options": {"a)": "PROFIBUS", "b)": "Modbus"},
        "action": "search",
        "query": "PROFIBUS Modbus",
    })
    plan = VisionPlan.model_validate_json(vision_raw, strict=True)
    assert plan.options == {"A": "PROFIBUS", "B": "Modbus"}


def test_r10_ocr_and_vision_support_five_options_a_through_e():
    five_dict = {"A": "1", "B": "2", "C": "3", "D": "4", "E": "5"}
    five_list = ["a) 1", "b) 2", "c) 3", "d) 4", "e) 5"]

    draft_dict = OcrDraft.model_validate_json(
        json.dumps({
            "question": "Chọn 1 trong 5 phương án:",
            "options": five_dict,
        }),
        strict=True,
    )
    assert draft_dict.options == five_dict

    plan_list = VisionPlan.model_validate_json(
        json.dumps({
            "question": "Chọn 1 trong 5 phương án:",
            "options": five_list,
            "action": "search",
            "query": "5 options",
        }),
        strict=True,
    )
    assert plan_list.options == five_dict


def test_r11_ocr_and_vlm_propagate_chat_output_limit_error():
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    async def complete_limit(messages):
        raise ChatOutputLimitError("output limit hit")

    class DummyChat:
        complete = staticmethod(complete_limit)
        complete_thinking = staticmethod(complete_limit)

        async def answer(self, **kwargs):
            raise AssertionError("should not reach answer")

    app = FastAPI()
    app.state.complete_ocr = complete_limit
    app.state.chat = DummyChat()
    app.state.telemetry = TelemetryStore()

    @app.exception_handler(ChatOutputLimitError)
    async def handle_limit(request, exc):
        return JSONResponse(status_code=502, content={"code": "llm_output_limit", "detail": str(exc)})

    app.include_router(agentic_rag_router, prefix="/v1")
    sample_png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="

    with TestClient(app) as client:
        for path in ("/v1/chat/ocr", "/v1/chat/vlm"):
            resp = client.post(path, json={"image": sample_png})
            assert resp.status_code == 502
            assert resp.json()["code"] == "llm_output_limit"


# --- R05, R12, R13: Calculator fixes ---


def test_r05_calculator_preserves_precision_for_tiny_non_zero_floats():
    bit_time_10g = safe_calculate("1 / 10e9")
    assert bit_time_10g != "0"
    assert math.isclose(float(bit_time_10g), 1e-10, rel_tol=1e-9)

    slot_time = safe_calculate("512 / 1e10")
    assert slot_time != "0"
    assert math.isclose(float(slot_time), 5.12e-8, rel_tol=1e-9)

    assert safe_calculate("0.0 * -1.0") == "0"


def test_r12_calculator_rejects_caret_with_exponentiation_guidance():
    with pytest.raises(CalculationError, match=r"\*\*"):
        safe_calculate("2^10")
    with pytest.raises(CalculationError, match=r"\*\*"):
        safe_calculate("10^(30/10)")
    assert safe_calculate("2**10") == "1024"


def test_r13_calculator_rejects_vietnamese_decimal_comma():
    for bad in ("2,5*4", "1,5 * 1000", "x = 0,25 * 8; x", "(2,5) * 4", "1,5 + 2,5"):
        with pytest.raises(CalculationError, match="decimal comma"):
            safe_calculate(bad)
    # Multi-expression tuple with space after comma remains supported.
    assert safe_calculate("9600 / 11, 9600 * 8 / 11") == "[872.727273, 6981.818182]"
    # Normal decimal dot works.
    assert safe_calculate("2.5 * 4") == "10"


# --- R23: Calculator retry after calculation gate + error ---


def test_r23_calculation_gate_plus_error_grants_one_repair_turn():
    captured_turns: list[dict] = []
    replies = iter([
        # Turn 0: model tries to answer without calling calculate -> gate intercepts
        json.dumps({"action": "answer", "answer": "870", "evidence_ids": ["E1"]}),
        # Turn 1: model calls calculate with invalid syntax (e.g. f-string or ^)
        json.dumps({"action": "calculate", "expression": "print(9600 / 11)"}),
        # Turn 2 (bonus repair turn): model fixes expression and calls calculate again
        json.dumps({"action": "calculate", "expression": "9600 / 11"}),
        # Final turn receives verified calculation
        json.dumps({"answer": "872.73 ký tự/s", "evidence_ids": ["E1"]}),
    ])

    async def search(query: str):
        return [_passage("c1", "UART 9600 bit/s dùng 11 bit mỗi ký tự.")]

    async def expand(anchor):
        return []

    async def complete(messages):
        captured_turns.append(json.loads(messages[1]["content"]))
        return next(replies)

    result = asyncio.run(
        AgenticRAG(search=search, expand=expand, complete=complete, max_steps=2).answer(
            Question(question="Ở 9600 bit/s mỗi giây truyền được bao nhiêu ký tự?")
        )
    )
    assert result["llm_calls"] == 4
    assert result["followups"][0]["status"] == "error"
    assert result["followups"][1]["status"] == "ok"
    assert captured_turns[-1]["calculations"] == [
        {"expression": "9600 / 11", "result": "872.727273"}
    ]
    assert result["answer"] == "872.73 ký tự/s"


# --- R24: Unanswerable recovery must not accept ungrounded concrete option ---


def test_r24_unanswerable_recovery_keeps_unanswerable_when_final_has_no_evidence():
    options = {
        "A": "Tài liệu không đề cập đến giao thức này.",
        "B": "100 Mbps",
        "C": "10 Mbps",
        "D": "1 Gbps",
    }
    replies = iter([
        # Step 0: correctly selects unanswerable option A with empty evidence -> triggers recovery
        json.dumps({"action": "answer", "selected_option": "A", "answer": "A", "evidence_ids": []}),
        # Step 1: recovery search_again
        json.dumps({"action": "search_again", "query": "EtherCAT tốc độ truyền"}),
        # Final turn: model hallucinates concrete option B while still having evidence_ids: []
        json.dumps({"selected_option": "B", "answer": "B", "evidence_ids": []}),
    ])

    async def search(query: str):
        return [_passage("c1", "PROFIBUS-DP hỗ trợ tốc độ đến 12 Mbps.")]

    async def expand(anchor):
        return []

    async def complete(messages):
        return next(replies)

    result = asyncio.run(
        AgenticRAG(search=search, expand=expand, complete=complete, max_steps=2).answer(
            Question(question="Tốc độ truyền chuẩn của EtherCAT là bao nhiêu?", options=options)
        )
    )
    assert result["selected_option"] == "A"
    assert result["answer"] == "A"
    assert result["citations"] == []


# --- R30: Explanation mode does not leak internal E1/E2 IDs ---


def test_r30_explanation_prompt_and_scrubber_remove_evidence_id_leaks():
    ctx = pack_context([], budget=24000)
    for builder in (build_decision_messages, build_final_messages):
        system = builder("Câu hỏi?", ctx, options={"A": "1", "B": "2"}, explain=True)[0]["content"]
        assert "dựa trên E1" not in system
        assert "Không nhắc mã bằng chứng" in system

    assert _strip_evidence_id_mentions("Theo E1, RS-485 dùng truyền vi sai.") == "RS-485 dùng truyền vi sai."
    assert (
        _strip_evidence_id_mentions("B. 12 Mbps. Theo E1 và E2, PROFIBUS-DP đạt tối đa 12 Mbps (E1, E2).")
        == "B. 12 Mbps. PROFIBUS-DP đạt tối đa 12 Mbps."
    )
    assert _strip_evidence_id_mentions("Giá trị là 120 Ω, dựa trên E1.") == "Giá trị là 120 Ω."
    # Telecom E1 channel must not be stripped.
    assert _strip_evidence_id_mentions("Kênh E1 có tốc độ 2,048 Mbps.") == "Kênh E1 có tốc độ 2,048 Mbps."

    replies = iter([
        json.dumps({
            "action": "answer",
            "selected_option": "B",
            "answer": "Theo E1, PROFIBUS-DP đạt tối đa 12 Mbps (E1).",
            "evidence_ids": ["E1"],
        })
    ])

    async def search(query: str):
        return [_passage("c1", "PROFIBUS-DP đạt tốc độ truyền tối đa 12 Mbps.")]

    async def expand(anchor):
        return []

    async def complete(messages):
        return next(replies)

    result = asyncio.run(
        AgenticRAG(search=search, expand=expand, complete=complete, max_steps=2).answer(
            Question(
                question="Tốc độ tối đa của PROFIBUS-DP là bao nhiêu?",
                options={"A": "1 Mbps", "B": "12 Mbps"},
                explain=True,
            )
        )
    )
    assert result["selected_option"] == "B"
    assert result["answer"] == "PROFIBUS-DP đạt tối đa 12 Mbps."
    assert "E1" not in result["answer"]


# --- R28: deploy/compose.yaml forwards LLM_TIMEOUT_SECONDS and CHAT_CONTEXT_CHARS ---


def test_r28_compose_forwards_timeout_and_context_chars():
    compose_text = Path("deploy/compose.yaml").read_text(encoding="utf-8")
    assert "LLM_TIMEOUT_SECONDS:" in compose_text
    assert "CHAT_CONTEXT_CHARS:" in compose_text
