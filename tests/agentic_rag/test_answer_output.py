import asyncio
import json
from types import SimpleNamespace

import pytest

from packages.modules.agentic_rag.api import _run_chat, vision_chat
from packages.modules.agentic_rag.context import pack_context
from packages.modules.agentic_rag.prompts import build_decision_messages, build_final_messages
from packages.modules.agentic_rag.schemas import Question
from packages.modules.agentic_rag.service import AgenticRAG
from packages.modules.agentic_rag.vision import VisionRequest
from packages.modules.chat.context import NO_INFORMATION
from packages.modules.retrieval.domain.models import RetrievedPassage
from packages.observability import TelemetryStore


@pytest.mark.parametrize("path", ["direct", "final", "correction"])
@pytest.mark.parametrize(
    ("mode", "selection", "expected"),
    [
        ("single", {"selected_option": "B"}, "B"),
        ("single", {}, "B"),
        ("multiple", {"selected_options": ["c", "A", "A"]}, "A, C"),
        ("multiple", {"selected_options": []}, NO_INFORMATION),
    ],
)
def test_mcq_answer_contains_only_normalized_selection_after_every_answer_path(path, mode, selection, expected):
    passage = RetrievedPassage(
        chunk_id="c1", score=1.0, text="Supported facts.", source_uri="local://book.md", heading_path=[],
    )
    answer = {"answer": "B. Model explanation that must not reach the user.", "evidence_ids": ["E1"], **selection}
    replies = []
    if path == "direct":
        replies.append(json.dumps({"action": "answer", **answer}))
    elif path == "correction":
        replies.append(json.dumps({**answer, "evidence_ids": ["E99"]}))
    replies.extend([json.dumps(answer)] * 4)
    seen_messages = []

    async def search(query):
        return [passage]

    async def expand(anchor):
        return []

    async def complete(messages):
        seen_messages.append(messages)
        return replies.pop(0)

    result = asyncio.run(AgenticRAG(
        search=search, expand=expand, complete=complete, agent_enabled=path == "direct", max_steps=1,
    ).answer(Question(
        question="Which systems belong to this group?", answer_mode=mode,
        options={"A": "Alpha", "B": "Beta", "C": "Gamma"},
    )))

    assert result["answer"] == expected
    assert result["citations"][0]["chunk_id"] == "c1"
    if mode == "multiple":
        assert result["selected_options"] == ([] if expected == NO_INFORMATION else ["A", "C"])
    else:
        assert result["selected_option"] == "B"
    if path == "correction":
        assert len(seen_messages) == 2
        assert "E99" in seen_messages[-1][-1]["content"] or "evidence ID" in seen_messages[-1][-1]["content"]


@pytest.mark.parametrize("builder", [build_decision_messages, build_final_messages])
@pytest.mark.parametrize("mode", ["open", "single", "multiple"])
def test_every_answer_prompt_prohibits_reason_and_uses_answer_only_examples(builder, mode):
    messages = builder(
        "Question?", pack_context([], budget=24000),
        options=None if mode == "open" else {"A": "Alpha", "B": "Beta", "C": "Gamma"},
        multiple=mode == "multiple",
    )
    system = messages[0]["content"]
    assert "KHÔNG sinh trường `reason`" in system or "Không sinh `reason`" in system
    assert "không giải thích" in system
    examples = [json.loads(line.strip()) for line in system.splitlines() if line.strip().startswith("{")]
    assert examples
    assert all("reason" not in example for example in examples)
    answer_examples = [example for example in examples if "answer" in example]
    if mode == "single":
        assert answer_examples[-1]["answer"] == answer_examples[-1]["selected_option"]
    elif mode == "multiple":
        assert answer_examples[-1]["answer"] == ", ".join(answer_examples[-1]["selected_options"])


def test_api_answer_latency_matches_text_answering_time(monkeypatch):
    elapsed = 0.0
    monkeypatch.setattr("packages.observability.time.perf_counter", lambda: elapsed)
    draft = {"question": "Question from image?", "options": {}, "answer_mode": "single"}

    async def complete_ocr(messages):
        nonlocal elapsed
        elapsed += 7.5
        return json.dumps(draft)

    async def answer(**kwargs):
        nonlocal elapsed
        elapsed += 2.25
        return {"answer": "Result", "llm_calls": 1}

    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        telemetry=TelemetryStore(), complete_ocr=complete_ocr, chat=SimpleNamespace(answer=answer),
    )))
    result = asyncio.run(_run_chat(
        request, message="Question?", top_k=8,
    ))
    performance = result["performance"]
    assert performance["answer_ms"] == 2250
    assert performance["ocr_ms"] == 0
    assert performance["total_ms"] == 2250
    assert result["llm_calls"] == 1


def test_vlm_answer_latency_excludes_vision_plan_and_total_retains_both(monkeypatch):
    elapsed = 0.0
    monkeypatch.setattr("packages.observability.time.perf_counter", lambda: elapsed)

    async def complete(messages):
        nonlocal elapsed
        elapsed += 7.5
        return json.dumps({"action": "search", "question": "Question?", "query": "PROFIBUS"})

    async def answer(**kwargs):
        nonlocal elapsed
        assert kwargs["explain"] is True
        elapsed += 2.25
        return {"answer": "Grounded explanation.", "llm_calls": 1}

    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        telemetry=TelemetryStore(), chat=SimpleNamespace(complete=complete, answer=answer),
    )))
    result = asyncio.run(vision_chat(VisionRequest(image="data:image/png;base64,test", explain=True), request))
    performance = result["performance"]
    assert performance["answer_ms"] == 2250
    assert performance["total_ms"] == 9750
    assert performance["steps"][0]["name"] == "vision_plan"
    assert performance["steps"][0]["duration_ms"] == 7500
    assert result["llm_calls"] == 2
