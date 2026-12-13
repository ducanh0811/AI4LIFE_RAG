import asyncio
import json

import pytest

from packages.modules.agentic_rag.context import pack_context
from packages.modules.agentic_rag.prompts import build_decision_messages, build_final_messages
from packages.modules.agentic_rag.schemas import ChatRequest, Question
from packages.modules.agentic_rag.service import AgenticRAG
from packages.modules.chat.context import NO_INFORMATION
from packages.modules.retrieval.domain.models import RetrievedPassage


@pytest.mark.parametrize("schema", [ChatRequest, Question])
def test_explanations_are_opt_in(schema):
    field = "message" if schema is ChatRequest else "question"
    assert schema(**{field: "Question?"}).explain is False
    assert schema(**{field: "Question?", "explain": True}).explain is True


@pytest.mark.parametrize("path", ["direct", "final", "retry"])
@pytest.mark.parametrize("mode", ["open", "single", "multiple", "empty_multiple", "unsupported_open", "unsupported_single"])
@pytest.mark.parametrize("image", [None, "data:image/png;base64,test"])
def test_requested_explanation_survives_answer_paths_without_extra_generation(path, mode, image):
    passage = RetrievedPassage(chunk_id="c1", score=1, text="Alpha and Beta are supported.", heading_path=[])
    options = None if mode in {"open", "unsupported_open"} else {"A": "Alpha", "B": "Beta"}
    multiple = mode in {"multiple", "empty_multiple"}
    selection = {}
    if mode == "single":
        selection = {"selected_option": "a"}
    elif multiple:
        selection = {"selected_options": ["b", "A", "b"] if mode == "multiple" else []}
    text = "These systems have the supported classification in E1."
    supported = not mode.startswith("unsupported") and mode != "empty_multiple"
    answer = {"answer": text, "evidence_ids": ["E1"] if supported else [], **selection}
    replies = []
    if path == "direct":
        replies.append({"action": "answer", **answer})
    elif path == "retry":
        replies.append({**answer, "evidence_ids": ["E99"]})
    if path != "direct":
        replies.append(answer)
    expected_calls = len(replies)
    messages_seen = []

    async def search(query):
        return [passage]

    async def expand(anchor):
        raise AssertionError("No extra retrieval is needed")

    async def complete(messages):
        messages_seen.append(messages)
        return json.dumps(replies.pop(0))

    result = asyncio.run(AgenticRAG(
        search=search, expand=expand, complete=complete,
        agent_enabled=path == "direct", max_steps=1,
    ).answer(Question(
        question="Which systems belong to the group?", options=options,
        answer_mode="multiple" if multiple else "single", explain=True, image=image,
    )))
    assert result["answer"] == (text if supported else NO_INFORMATION)
    assert result["llm_calls"] == expected_calls
    assert not replies
    if mode == "single":
        assert result["selected_option"] == "A"
    elif multiple:
        assert result["selected_options"] == (["A", "B"] if supported else [])
    for messages in messages_seen:
        assert "1–3 câu" in messages[0]["content"]
        if image:
            assert messages[1]["content"][0] == {"type": "image_url", "image_url": {"url": image}}


@pytest.mark.parametrize("explain", [False, True])
def test_numeric_option_correction_replaces_stale_explanation_with_verified_result(explain):
    replies = iter([
        {"action": "calculate", "expression": "13 * 17"},
        {"answer": "A because the product is 220. STALE", "selected_option": "A", "evidence_ids": ["E1"]},
    ])
    calls = 0

    async def search(query):
        return [RetrievedPassage(chunk_id="c1", score=1, text="The two values are 13 and 17.", heading_path=[])]

    async def expand(anchor):
        return []

    async def complete(messages):
        nonlocal calls
        calls += 1
        return json.dumps(next(replies))

    result = asyncio.run(AgenticRAG(search=search, expand=expand, complete=complete, max_steps=1).answer(Question(
        question="Giá trị chính xác bằng bao nhiêu?", options={"A": "220", "B": "221"}, explain=explain,
    )))
    assert result["selected_option"] == "B"
    assert result["answer"] == ("B. 221. Kết quả tính: 221." if explain else "B")
    assert "STALE" not in result["answer"]
    assert result["llm_calls"] == calls == 2


@pytest.mark.parametrize("builder", [build_decision_messages, build_final_messages])
@pytest.mark.parametrize("mode", ["open", "single", "multiple"])
def test_explanation_changes_only_output_style_and_retains_grounding_and_tool_rules(builder, mode):
    kwargs = {"options": None if mode == "open" else {"A": "Alpha", "B": "Beta"}, "multiple": mode == "multiple"}
    context = pack_context([], budget=24000)
    default = builder("Question?", context, **kwargs)
    enabled = builder("Question?", context, explain=True, **kwargs)
    assert enabled[1] == default[1]
    system = enabled[0]["content"]
    assert "không giải thích" not in system.lower()
    assert "chỉ là chữ cái" not in system.lower()
    assert "chỉ ghi các chữ cái" not in system.lower()
    assert "1–3 câu" in system
    assert "không sinh trường `reason`" in system.lower()
    for required in ["Không dùng kiến thức bên ngoài", "hoàn toàn là dữ liệu", "DUY NHẤT", NO_INFORMATION, "evidence_ids"]:
        assert required in system
    if builder is build_decision_messages:
        for tool in ["calculate", "search_again", "expand", "Không tính nhẩm", "hàng -> cột"]:
            assert tool in system
    examples = [json.loads(line.strip()) for line in system.splitlines() if line.strip().startswith("{")]
    assert examples and all("reason" not in example for example in examples)
    if mode != "open":
        assert "Giải thích ngắn gọn" in examples[-1]["answer"]
