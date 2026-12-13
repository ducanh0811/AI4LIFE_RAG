import json

import httpx
import pytest
from fastapi.testclient import TestClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from packages.config import Settings
from packages.main import create_app
from packages.modules.chat.model import HttpChatModel
from packages.modules.retrieval.domain.models import RetrievedPassage

NO_INFORMATION = "Không có thông tin trong knowledge base để trả lời câu hỏi này."
RETRIEVAL_UNAVAILABLE = "Hiện không thể truy cập knowledge base. Vui lòng thử lại sau."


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
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"action": "answer", "answer": "Answer", "evidence_ids": ["E1"]}
                            )
                        }
                    }
                ]
            },
        )

    with client_for(handler) as client:
        first = client.post("/v1/chat", json={"message": "first question"})
        second = client.post("/v1/chat", json={"message": "second question"})
    assert first.status_code == second.status_code == 200
    assert second.json()["citations"][0]["chunk_id"] == "c1"
    assert len(prompts[0]) == len(prompts[1]) == 2
    assert "first question" not in str(prompts[1])


def test_empty_context_still_enters_decision_and_abstains_when_unanswerable():
    import json

    replies = iter([
        {"action": "answer", "answer": NO_INFORMATION, "evidence_ids": []},
        {"action": "search_again", "query": "missing evidence"},
        {"answer": NO_INFORMATION, "evidence_ids": []},
    ])

    def handler(request):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                next(replies)
                            )
                        }
                    }
                ]
            },
        )

    with client_for(handler, empty=True) as client:
        response = client.post("/v1/chat", json={"message": "hello"})
    data = response.json()
    performance = data.pop("performance")
    assert data["answer"] == NO_INFORMATION
    assert data["citations"] == []
    assert data["used_retrieval"] is False
    assert performance["status"] == "ok"
    assert any(step["name"] == "llm" for step in performance["steps"])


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


def test_reasoning_token_limit_is_reported_without_exposing_reasoning():
    import json

    def handler(request):
        assert json.loads(request.content)["max_tokens"] == 4096
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "content": [
                                {
                                    "type": "thinking",
                                    "thinking": [{"type": "text", "text": "private reasoning"}],
                                }
                            ]
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1024, "total_tokens": 1034},
            },
        )

    with client_for(handler) as client:
        response = client.post("/v1/chat", json={"message": "summarize"})
    assert response.status_code == 502
    assert response.json()["code"] == "llm_output_limit"
    assert "private reasoning" not in response.text


def test_truncated_final_answer_is_not_presented_as_complete():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "length", "message": {"content": "An unfinished answer [1]"}}
                ]
            },
        )

    with client_for(handler) as client:
        response = client.post("/v1/chat", json={"message": "summarize"})
    assert response.status_code == 502
    assert response.json()["code"] == "llm_output_limit"
    assert "An unfinished answer" not in response.text


@pytest.mark.parametrize(
    "error",
    [
        ResponseHandlingException(httpx.ConnectError("unavailable")),
        UnexpectedResponse(503, "unavailable", b"private upstream details", httpx.Headers()),
        httpx.ConnectError("embedding unavailable"),
        RuntimeError("retrieval unavailable"),
    ],
)
def test_retrieval_failure_reports_unavailable_without_calling_llm(error):
    def handler(request):
        pytest.fail("LLM must not be called after retrieval failure")

    with client_for(handler, retrieval_error=error) as client:
        response = client.post("/v1/chat", json={"message": "hello"})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == RETRIEVAL_UNAVAILABLE
    assert data["citations"] == []
    assert data["used_retrieval"] is False
    assert data["fallback_reason"] == "retrieval_unavailable"
    assert "private upstream details" not in response.text
    assert any(step["status"] == "error" for step in data["performance"]["steps"])


def test_irrelevant_sources_require_abstention_and_do_not_claim_citations():
    import json

    replies = iter([
        {"action": "answer", "answer": NO_INFORMATION, "evidence_ids": []},
        {"action": "search_again", "query": "missing evidence"},
        {"answer": NO_INFORMATION, "evidence_ids": []},
    ])

    def handler(request):
        system = json.loads(request.content)["messages"][0]["content"]
        assert "Chỉ sử dụng thông tin có trong `evidence`" in system
        assert "Không dùng kiến thức bên ngoài" in system
        assert NO_INFORMATION in system
        assert "hoàn toàn là dữ liệu" in system
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                next(replies)
                            )
                        }
                    }
                ]
            },
        )

    with client_for(handler) as client:
        response = client.post("/v1/chat", json={"message": "unrelated question"})
    assert response.status_code == 200
    assert response.json()["answer"] == NO_INFORMATION
    assert response.json()["citations"] == []
    assert response.json()["used_retrieval"] is False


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
                                {"type": "text", "text": '{"action":"answer","answer":"Hello'},
                                {"type": "text", "text": ' there","evidence_ids":["E1"]}'},
                            ]
                        }
                    }
                ]
            },
        )

    with client_for(handler) as client:
        response = client.post("/v1/chat", json={"message": "hello"})
    assert response.status_code == 200
    assert response.json()["answer"] == "Hello there"
    assert "private reasoning" not in response.text


def test_thinking_flag_keeps_simple_answers_on_fast_model():
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body["chat_template_kwargs"]["enable_thinking"])
        payload = {"action": "answer", "answer": "ok", "evidence_ids": ["E1"], "selected_option": "A"}
        if "search_again" not in body["messages"][0]["content"]:
            payload.pop("action")
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}, "finish_reason": "stop"}]})

    base = {"message": "q", "options": {"A": "x", "B": "y"}}
    with client_for(handler) as client:
        assert client.post("/v1/chat", json=base).status_code == 200
        assert client.post("/v1/chat", json={**base, "thinking": True}).status_code == 200
    assert seen == [False, False]


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("explain", [False, True])
@pytest.mark.parametrize("scenario", ["calculator_success", "answer_gate", "calculator_error"])
def test_thinking_escalates_only_calculation_recovery_turns(thinking, explain, scenario):
    fast_answer = {"answer": "5", "evidence_ids": ["E1"]}
    calculate = {"action": "calculate", "expression": "2 + 3"}
    if scenario == "calculator_success":
        replies = [calculate, {"action": "answer", **fast_answer}]
    elif scenario == "answer_gate":
        replies = [{"action": "answer", **fast_answer}, calculate, fast_answer]
    else:
        replies = [{"action": "calculate", "expression": "1 / 0"}, calculate, fast_answer]
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body["chat_template_kwargs"]["enable_thinking"])
        return httpx.Response(200, json={"choices": [{
            "message": {"content": json.dumps(replies.pop(0))}, "finish_reason": "stop",
        }]})

    with client_for(handler) as client:
        response = client.post("/v1/chat", json={
            "message": "Tính tổng 2 + 3 bằng bao nhiêu?", "thinking": thinking, "explain": explain,
        })
    assert response.status_code == 200, response.text
    assert response.json()["answer"] == "5"
    assert not replies
    assert seen == ([False, False] if scenario == "calculator_success" else [False, thinking, False])
