import json

from packages.modules.agentic_rag.context import pack_context
from packages.modules.agentic_rag.prompts import (
    DECISION_SYSTEM_PROMPT,
    FINAL_SYSTEM_PROMPT,
    build_decision_messages,
    build_final_messages,
)
from packages.modules.chat.context import NO_INFORMATION
from packages.modules.retrieval.domain.models import RetrievedPassage


def _passage(chunk_id: str, text: str) -> RetrievedPassage:
    return RetrievedPassage(
        chunk_id=chunk_id,
        score=0.9,
        text=text,
        heading_path=["Chương 2", "2.1.2"],
        source_uri="local://book.md",
        metadata={
            "ingestion_job_id": "job1",
            "pages": [31, 32],
            "content_type": "prose",
            "title": "Mã hóa đường truyền",
            "summary": "Summary should NOT be sent to LLM",
            "keywords": ["kw1", "kw2"],
        },
    )


def test_pack_context_sends_only_six_clean_fields_and_deduplicates():
    p1 = _passage("c1", "Nội dung gốc.")
    p1_dup = _passage("c1", "Nội dung gốc.")
    context = pack_context([p1, p1_dup], budget=24000)

    assert list(context.passages.keys()) == ["E1"]
    item = context.prompt_items[0]
    assert set(item.keys()) == {"id", "heading", "pages", "type", "title", "text"}
    assert item["id"] == "E1"
    assert item["pages"] == [31, 32]
    assert item["type"] == "prose"
    assert item["title"] == "Mã hóa đường truyền"
    assert item["text"] == "Nội dung gốc."


def test_prompts_enforce_concise_qa_no_options_and_previous_actions():
    context = pack_context([_passage("c1", "Nội dung gốc.")], budget=24000)
    turn1 = build_decision_messages("Mã hóa đường truyền là gì?", context)
    turn2 = build_decision_messages(
        "Mã hóa đường truyền là gì?",
        context,
        previous_actions=[{"action": "expand", "title": "Mã hóa đường truyền", "status": "ok"}],
    )
    final = build_final_messages("Mã hóa đường truyền là gì?", context)

    assert "không giải thích dài dòng" in DECISION_SYSTEM_PROMPT
    assert "không giải thích dài dòng" in FINAL_SYSTEM_PROMPT
    assert NO_INFORMATION in DECISION_SYSTEM_PROMPT
    assert NO_INFORMATION in FINAL_SYSTEM_PROMPT

    p1 = json.loads(turn1[1]["content"])
    p2 = json.loads(turn2[1]["content"])
    pf = json.loads(final[1]["content"])
    assert "options" not in p1 and "previous_actions" not in p1
    assert p2["previous_actions"] == [
        {"action": "expand", "title": "Mã hóa đường truyền", "status": "ok"}
    ]
    assert "options" not in pf and "previous_actions" not in pf


def test_calculator_error_prompts_for_a_corrected_expression():
    context = pack_context([], budget=24000)
    error = {"action": "calculate", "status": "error", "error": "unsupported function: print"}
    initial = build_decision_messages("Tính tỉ số hai thời gian.", context)
    retry = build_decision_messages("Tính tỉ số hai thời gian.", context, previous_actions=[error])

    assert "`print(...)` hay f-string" in initial[0]["content"]
    assert "sửa biểu thức và gọi lại `calculate`" not in initial[0]["content"]
    assert "sửa biểu thức và gọi lại `calculate`" in retry[0]["content"]
    assert json.loads(retry[1]["content"])["previous_actions"] == [error]
