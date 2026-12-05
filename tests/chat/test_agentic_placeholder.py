from fastapi.testclient import TestClient

from packages.config import Settings
from packages.main import create_app


def test_agentic_endpoint_reports_placeholder_without_calling_a_provider():
    client = TestClient(create_app(Settings(_env_file=None)))
    response = client.post("/v1/chat/agentic", json={"message": "question"})
    assert response.status_code == 501
    assert response.json()["detail"]["code"] == "agentic_rag_not_implemented"


def test_monitoring_distinguishes_working_chat_from_agentic_placeholder():
    client = TestClient(create_app(Settings(_env_file=None)))
    config = client.get("/v1/monitoring/configuration").json()
    assert config["chat_pipeline"] == "single_pass_rag"
    assert config["agentic_rag"] == "placeholder"
    assert config["rerank_enabled"] is False
