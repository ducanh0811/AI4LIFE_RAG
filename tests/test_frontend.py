from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

import httpx
from fastapi.testclient import TestClient

from packages.config import Settings
from packages.main import create_app
from packages.modules.chat.model import HttpChatModel
from packages.modules.retrieval.domain.models import RetrievedPassage


def test_asset_paths_resolve_when_live_server_serves_repo_root():
    class Assets(HTMLParser):
        paths = []

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == "script" and attrs.get("src"):
                self.paths.append(attrs["src"])
            if tag == "link" and attrs.get("rel") == "stylesheet":
                self.paths.append(attrs["href"])

    root = Path(__file__).resolve().parents[1]
    parser = Assets()
    parser.feed((root / "frontend/index.html").read_text(encoding="utf-8"))
    assert len(parser.paths) == 2
    for asset in parser.paths:
        resolved = urljoin("/frontend/index.html", asset)
        assert resolved.startswith("/frontend/assets/")
        assert (root / resolved.lstrip("/")).is_file()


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


def test_frontend_and_monitoring_do_not_need_infrastructure_to_load():
    # No lifespan: static files and empty aggregate telemetry need no model/store calls.
    client = TestClient(create_app())
    page = client.get("/")
    assert page.status_code == 200
    assert "AI4LIFE" in page.text
    assert client.get("/assets/app.mjs").status_code == 200
    data = client.get("/v1/monitoring/metrics").json()
    assert data["sample_count"] == 0
    assert data["p50_ms"] is None
    assert data["traces"] == []


def test_unknown_assets_cannot_fall_back_to_the_application_html():
    client = TestClient(create_app())
    assert client.get("/assets/not-found.mjs").status_code == 404
    assert client.get("/v1/missing-api").status_code == 404


def test_benchmark_and_prepared_chunks_ingestion_are_served_without_llm_profile():
    client = TestClient(create_app())
    html = client.get("/").text
    assert 'data-view="benchmark"' in html
    assert 'id="view-benchmark"' in html
    assert 'id="processing-profile"' not in html
    assert 'scripts.prepare_book' in html
    assert '.chunks.json' in html
    for name in ("benchmark.mjs", "benchmark-view.mjs"):
        assert client.get("/assets/" + name).status_code == 200


def test_frontend_modules_and_styles_revalidate_after_deployment():
    client = TestClient(create_app())
    for path in ("/", "/assets/app.mjs", "/assets/ingestion.mjs", "/assets/style.css"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-cache"
        if path.startswith("/assets/") and "etag" in response.headers:
            cached = client.get(path, headers={"If-None-Match": response.headers["etag"]})
            assert cached.status_code == 304
            assert cached.headers["cache-control"] == "no-cache"


def test_browser_favicon_request_returns_an_image():
    client = TestClient(create_app())
    response = client.get("/favicon.ico")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/svg+xml")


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
        assert [step["name"] for step in trace["steps"]] == ["retrieval", "context", "llm"]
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
