import json

import httpx
from fastapi.testclient import TestClient

from packages.config import Settings
from packages.main import create_app
from packages.modules.chat.model import HttpChatModel
from packages.modules.retrieval.domain.models import RetrievedPassage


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


def test_chat_with_image_transcribes_for_retrieval_and_sends_image_to_model():
    image = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jS9sAAAAASUVORK5CYII="
    )
    draft = {
        "question": "PROFIBUS dùng cơ chế nào?",
        "options": {"A": "Chuyển thẻ bài", "B": "CSMA/CD"},
        "answer_mode": "single",
    }
    answer = {
        "action": "answer",
        "answer": "A. Chuyển thẻ bài",
        "selected_option": "A",
        "evidence_ids": ["E1"],
    }
    requests = []
    retriever_calls = []

    def handler(request):
        requests.append(json.loads(request.content)["messages"])
        content = draft if len(requests) == 1 else answer
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content)}}]})

    with _build_client(handler, retriever_calls=retriever_calls) as client:
        result = client.post("/v1/chat/agentic", json={"image": image})
        invalid = client.post("/v1/chat/agentic", json={"image": "https://example.com/q.png"})
        blank = client.post("/v1/chat/agentic", json={"message": "  "})

    image_part = {"type": "image_url", "image_url": {"url": image}}
    assert result.status_code == 200
    assert requests[0][-1]["content"] == [image_part]
    assert requests[1][-1]["content"][0] == image_part
    assert json.loads(requests[1][-1]["content"][1]["text"])["options"] == draft["options"]
    assert retriever_calls[0]["message"] == draft["question"]
    assert result.json()["selected_option"] == "A"
    assert result.json()["image_draft"] == draft
    assert result.json()["llm_calls"] == 2
    assert invalid.status_code == 422
    assert blank.status_code == 422
    assert len(requests) == 2
