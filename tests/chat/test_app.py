import httpx
import pytest
from fastapi.testclient import TestClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from packages.config import Settings
from packages.main import create_app
from packages.modules.chat.model import HttpChatModel
from packages.modules.retrieval.domain.models import RetrievedPassage


def client_for(handler, *, empty=False, broken=False, retrieval_error=None):
    settings = Settings(llm_base_url="http://llm/v1", llm_model="test-model")

    class Retriever:
        async def retrieve(self, **kwargs):
            assert "user_id" not in kwargs and "agent_id" not in kwargs
            if retrieval_error is not None:
                raise retrieval_error
            if broken:
                raise RuntimeError("retrieval unavailable")
            return (
                []
                if empty
                else [
                    RetrievedPassage(
                        chunk_id="c1",
                        score=1,
                        text="A source",
                        heading_path=[],
                        source_uri="local://bucket/doc",
                    )
                ]
            )

    return TestClient(
        create_app(
            settings,
            retriever=Retriever(),
            model=HttpChatModel(settings, transport=httpx.MockTransport(handler)),
        )
    )


def test_each_request_is_independent_and_needs_no_auth_or_session():
    import json

    prompts = []

    def handler(request):
        body = json.loads(request.content) if request.content else {}
        if request.url.host == "retrieval":
            assert "user_id" not in body and "agent_id" not in body
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"chunk_id": "c1", "text": "A source", "source_uri": "local://bucket/doc"}
                    ]
                },
            )
        prompts.append(body["messages"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "Answer [1]"}}]})

    with client_for(handler) as client:
        first = client.post("/v1/chat", json={"message": "first question"})
        second = client.post("/v1/chat", json={"message": "second question"})
    assert first.status_code == second.status_code == 200
    assert second.json()["citations"][0]["chunk_id"] == "c1"
    assert len(prompts[0]) == len(prompts[1]) == 2
    assert "first question" not in str(prompts[1])


def test_empty_context_still_allows_a_normal_answer_without_citations():
    def handler(request):
        if request.url.host == "retrieval":
            return httpx.Response(200, json={"results": []})
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hello"}}]})

    with client_for(handler, empty=True) as client:
        response = client.post("/v1/chat", json={"message": "hello"})
    data = response.json()
    performance = data.pop("performance")
    assert data == {"answer": "Hello", "citations": [], "used_retrieval": False}
    assert performance["status"] == "ok"
    assert performance["total_ms"] >= 0


def test_upstream_failure_returns_502_instead_of_fabricating_an_answer():
    with client_for(lambda request: httpx.Response(503)) as client:
        assert client.post("/v1/chat", json={"message": "question"}).status_code == 502


def test_history_and_blank_messages_are_rejected():
    with client_for(lambda request: httpx.Response(500)) as client:
        assert client.post("/v1/chat", json={"message": "  "}).status_code == 422
        assert client.post("/v1/chat", json={"message": "hi", "history": []}).status_code == 422


def test_invalid_llm_response_returns_502():
    def handler(request):
        return httpx.Response(200, json={"results": []} if request.url.host == "retrieval" else {})

    with client_for(handler) as client:
        assert client.post("/v1/chat", json={"message": "question"}).status_code == 502


@pytest.mark.parametrize(
    "error",
    [
        ResponseHandlingException(httpx.ConnectError("unavailable")),
        UnexpectedResponse(503, "unavailable", b"private upstream details", httpx.Headers()),
        httpx.ConnectError("embedding unavailable"),
        RuntimeError("retrieval unavailable"),
    ],
)
def test_retrieval_failure_falls_back_to_normal_chat(error):
    import json

    def handler(request):
        messages = json.loads(request.content)["messages"]
        assert messages[-1] == {"role": "user", "content": "hello"}
        assert "Sources:" not in messages[0]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hello"}}]})

    with client_for(handler, retrieval_error=error) as client:
        response = client.post("/v1/chat", json={"message": "hello"})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Hello"
    assert data["citations"] == []
    assert data["used_retrieval"] is False
    assert data["fallback_reason"] == "retrieval_unavailable"
    assert "private upstream details" not in response.text
    assert any(step["status"] == "error" for step in data["performance"]["steps"])


def test_fallback_does_not_hide_llm_failure():
    with client_for(lambda request: httpx.Response(503), broken=True) as client:
        response = client.post("/v1/chat", json={"message": "hello"})
    assert response.status_code == 502
    assert response.json()["detail"] == "upstream provider unavailable"


def test_mistral_text_blocks_are_rendered_as_a_normal_answer():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": [
                                {
                                    "type": "thinking",
                                    "thinking": [{"type": "text", "text": "private reasoning"}],
                                },
                                {"type": "text", "text": "Hello"},
                                {"type": "text", "text": " there"},
                            ]
                        }
                    }
                ]
            },
        )

    with client_for(handler, broken=True) as client:
        response = client.post("/v1/chat", json={"message": "hello"})
    assert response.status_code == 200
    assert response.json()["answer"] == "Hello there"
    assert "private reasoning" not in response.text
