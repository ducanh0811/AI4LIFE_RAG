from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from packages import main


def readiness_client(monkeypatch, failing=None):
    calls = []

    class Probe:
        def __init__(self, name):
            self.name = name

        async def ping(self):
            calls.append(self.name)
            if self.name == failing:
                raise RuntimeError("dependency unavailable")

    container = SimpleNamespace(operation_store=Probe("Redis"))
    monkeypatch.setattr(main, "Container", lambda settings: container)
    app = main.create_app()
    app.state.retriever = SimpleNamespace(searcher=Probe("Qdrant"))
    app.state.graph_reader = Probe("Neo4j")
    return TestClient(app), calls


def test_live():
    client = TestClient(main.create_app())
    resp = client.get("/health/live")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ready_checks_all_required_stores(monkeypatch):
    client, calls = readiness_client(monkeypatch)
    resp = client.get("/health/ready")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ready"
    assert calls == ["Redis", "Qdrant", "Neo4j"]


@pytest.mark.parametrize("failing", ["Redis", "Qdrant", "Neo4j"])
def test_ready_returns_503_when_a_required_store_is_unavailable(monkeypatch, failing):
    client, _ = readiness_client(monkeypatch, failing)
    assert client.get("/health/ready").status_code == 503
