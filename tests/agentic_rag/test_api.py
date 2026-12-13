import json

import httpx
import pytest
from fastapi.testclient import TestClient

from packages.config import Settings
from packages.main import create_app
from packages.modules.chat.model import HttpChatModel
from packages.modules.retrieval.domain.models import RetrievedPassage


@pytest.mark.parametrize("action", ["search", "calculate"])
def test_vlm_selects_tool_from_image_in_one_call(action):
    image = "data:image/png;base64,AAAA"
    calls = []
    model_calls = []

    def handler(request):
        messages = json.loads(request.content)["messages"]
        model_calls.append(messages)
        if len(model_calls) == 1:
            assert messages[-1]["content"][0]["image_url"]["url"] == image
            reply = {"action": action, "question": "Bao nhiêu?", "query": "PROFIBUS",
                     "options": ["2", "3"] if action == "search" else {"A": "2", "B": "3"},
                     "expression": "1 + 1"}
        else:
            payload = json.loads(messages[-1]["content"])
            if action == "calculate":
                assert payload["calculations"][0]["result"] == "2"
                reply = {"answer": "A. 2", "selected_option": "A"}
            else:
                assert payload["evidence"]
                reply = {"action": "answer", "answer": "A. 2", "selected_option": "A", "evidence_ids": ["E1"]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})

    with _build_client(handler, retriever_calls=calls) as client:
        response = client.post("/v1/chat/vlm", json={"image": image})
    assert response.status_code == 200
    assert response.json()["selected_option"] == "A"
    assert response.json()["llm_calls"] == 2
    assert len(model_calls) == 2
    assert [call["message"] for call in calls] == ([] if action == "calculate" else ["PROFIBUS"])


def _build_client(handler, *, retriever_calls=None, passages=None):
    settings = Settings(llm_base_url="http://llm/v1", llm_model="test-model")
    calls = retriever_calls if retriever_calls is not None else []

    class Retriever:
        async def retrieve(self, **kwargs):
            calls.append(kwargs)
            if passages is not None:
                return passages
            return [
                RetrievedPassage(
                    chunk_id="c1",
                    score=1.0,
                    text="PROFIBUS dùng cơ chế chuyển thẻ bài.",
                    heading_path=["Chương 4"],
                    source_uri="local://book.md",
                    ordinal=10,
                    metadata={"ingestion_job_id": "job1", "pages": [120], "content_type": "prose"},
                )
            ]

    app = create_app(
        settings,
        retriever=Retriever(),
        model=HttpChatModel(settings, transport=httpx.MockTransport(handler)),
    )
    return TestClient(app)


def test_all_three_chat_endpoints_run_agentic_rag_with_top_k_8_top_n_30():
    calls = []

    def handler(request):
        body = json.loads(request.content)
        assert body["response_format"] == {"type": "json_object"}
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "action": "answer",
                                    "answer": "PROFIBUS dùng chuyển thẻ bài.",
                                    "evidence_ids": ["E1"],
                                }
                            )
                        }
                    }
                ]
            },
        )

    with _build_client(handler, retriever_calls=calls) as client:
        r1 = client.post("/v1/chat", json={"message": "Câu 1?"})
        r2 = client.post("/v1/chat/agentic", json={"message": "Câu 2?"})
        r3 = client.post("/v1/agentic/chat", json={"question": "Câu 3?"})

    assert r1.status_code == r2.status_code == r3.status_code == 200
    assert calls == [
        {"message": "Câu 1?", "top_k": 8, "top_n": 30, "mode": "hybrid"},
        {"message": "Câu 2?", "top_k": 8, "top_n": 30, "mode": "hybrid"},
        {"message": "Câu 3?", "top_k": 8, "top_n": 30, "mode": "hybrid"},
    ]
    for resp in (r1, r2, r3):
        body = resp.json()
        assert body["answer"] == "PROFIBUS dùng chuyển thẻ bài."
        assert body["citations"][0]["pages"] == [120]
        assert body["evidence"][0]["pdf_page"] == 120
        assert "performance" in body


def test_monitoring_reports_agentic_rag_as_active_chat_pipeline():
    with TestClient(create_app(Settings(_env_file=None))) as client:
        config = client.get("/v1/monitoring/configuration").json()
    assert config["chat_pipeline"] == "agentic_rag"
    assert config["agentic_rag"] == "enabled"
    assert config["rerank_enabled"] is False


def test_ocr_passes_image_to_model_and_returns_draft_without_retrieval():
    image = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jS9sAAAAASUVORK5CYII="
    )
    draft = {
        "question": "Tỷ số Tₛ/Tᵦ bằng bao nhiêu?",
        "options": {"A": "1,5", "B": "0,5", "C": "3,0", "D": "0,15"},
        "answer_mode": "single",
    }
    calls = []

    def handler(request):
        body = json.loads(request.content)
        assert body["messages"][-1]["content"] == [
            {"type": "image_url", "image_url": {"url": image}}
        ]
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(draft)}}]})

    with _build_client(handler, retriever_calls=calls) as client:
        result = client.post("/v1/chat/ocr", json={"image": image})
        invalid = client.post("/v1/chat/ocr", json={"image": "https://example.com/q.png"})

    assert result.status_code == 200
    assert result.json() == {**draft, "elapsed_ms": result.json()["elapsed_ms"]}
    assert result.json()["elapsed_ms"] >= 0
    assert invalid.status_code == 422
    assert calls == []
