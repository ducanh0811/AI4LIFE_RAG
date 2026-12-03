import httpx
from fastapi.testclient import TestClient

from packages.config import Settings
from packages.main import create_app
from packages.modules.chat.model import HttpChatModel
from packages.modules.retrieval.domain.models import RetrievedPassage


def client_for(handler, *, empty=False, broken=False):
    settings = Settings(llm_base_url="http://llm/v1", llm_model="test-model")

    class Retriever:
        async def retrieve(self, **kwargs):
            assert "user_id" not in kwargs and "agent_id" not in kwargs
            if broken:
                raise RuntimeError("retrieval unavailable")
            return (
                []
                if empty
                else [
                    RetrievedPassage(
                        chunk_id="c1",
                        doc_id="doc",
                        kb_id="kb",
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
