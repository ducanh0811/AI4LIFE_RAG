import shutil
import subprocess
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from packages.config import Settings
from packages.main import create_app
from packages.modules.chat.model import HttpChatModel
from packages.modules.retrieval.domain.models import RetrievedPassage


def test_explanation_toggle_captures_request_state_and_renders_selected_answer():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required to execute the ChatUI script")
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [node, str(root / "tests" / "chat_ui_explanation.cjs"), str(root / "chat_ui" / "index.html")],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_standalone_chat_ui_exists_with_mcq_and_thinking_toggle():
    root = Path(__file__).resolve().parents[1]
    index_html = root / "chat_ui" / "index.html"
    server_py = root / "chat_ui" / "server.py"
    assert index_html.is_file()
    assert server_py.is_file()
    html = index_html.read_text(encoding="utf-8")
    assert 'id="chat-form"' in html
    assert 'id="thinking-toggle"' in html
    assert 'id="opt-A"' in html and 'id="opt-D"' in html
    assert "data.citations" not in html


def test_live_server_cors_allows_local_preview_preflight_only():
    client = TestClient(create_app())
    for origin in ["http://localhost:5500", "http://127.0.0.1:5501"]:
        response = client.options(
            "/v1/chat",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == origin
        actual = client.get("/v1/monitoring/metrics", headers={"Origin": origin})
        assert actual.headers["access-control-allow-origin"] == origin
    denied = client.options(
        "/v1/chat",
        headers={"Origin": "https://unrelated.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in denied.headers


def test_api_serves_pure_backend_and_monitoring_without_old_frontend():
    client = TestClient(create_app())
    assert client.get("/").status_code == 404
    assert client.get("/assets/app.mjs").status_code == 404
    assert client.get("/v1/missing-api").status_code == 404
    data = client.get("/v1/monitoring/metrics").json()
    assert data["sample_count"] == 0
    assert data["p50_ms"] is None
    assert data["traces"] == []


def test_monitoring_matches_real_chat_usage_and_excludes_content():
    class Retriever:
        async def retrieve(self, **kwargs):
            return [
                RetrievedPassage(chunk_id="c1", score=1, text="private source", heading_path=[])
            ]

    settings = Settings(llm_base_url="http://provider/v1", llm_model="test-model")
    model = HttpChatModel(
        settings,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": '{"action":"answer","answer":"private answer","evidence_ids":["E1"]}'
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                },
            )
        ),
    )
    with TestClient(create_app(settings, retriever=Retriever(), model=model)) as client:
        response = client.post("/v1/chat", json={"message": "private question"})
        assert response.status_code == 200
        trace = response.json()["performance"]
        data = client.get("/v1/monitoring/metrics").json()
        assert data["sample_count"] == data["successful"] == 1
        assert data["traces"][0] == trace
        assert trace["usage"]["total_tokens"] == 14
        assert [step["name"] for step in trace["steps"]] == ["answering", "retrieval", "context", "llm"]
        assert trace["answer_ms"] == trace["steps"][0]["duration_ms"]
        assert trace["ocr_ms"] == 0
        assert "private question" not in str(data)
        assert "private answer" not in str(data)
        assert "private source" not in str(data)
        assert client.get("/v1/monitoring/metrics?kind=retrieval").json()["sample_count"] == 0
        assert client.get("/v1/monitoring/metrics?kind=invalid").status_code == 422


def test_failed_chat_is_counted_and_configuration_does_not_expose_credentials():
    class Retriever:
        async def retrieve(self, **kwargs):
            return [
                RetrievedPassage(chunk_id="c1", score=1, text="private source", heading_path=[])
            ]

    class Model:
        async def complete(self, **kwargs):
            raise RuntimeError("private model failure text")

    settings = Settings(llm_api_key="secret-key", llm_base_url="http://secret-host/v1")
    with TestClient(create_app(settings, retriever=Retriever(), model=Model())) as client:
        assert client.post("/v1/chat", json={"message": "question"}).status_code == 502
        data = client.get("/v1/monitoring/metrics").json()
        assert data["failed"] == 1
        assert data["active"] == 0
        assert data["traces"][0]["steps"][-1]["status"] == "error"
        assert "private source" not in str(data)
        assert "private model failure text" not in str(data)
        configuration = client.get("/v1/monitoring/configuration").json()
        assert configuration["conversation_memory"] is False
        assert "secret" not in str(configuration)
