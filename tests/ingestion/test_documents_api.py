from fastapi.testclient import TestClient

from packages.main import app
from packages.modules.ingestion.deps import get_ingestion_dispatcher
from packages.modules.ingestion.domain.indexing_operations import (
    CompensationState,
    IndexingOperation,
    IndexingOperationState,
)
from packages.modules.ingestion.services import inspection as inspection_module
from packages.modules.ingestion.services.dispatcher import IngestionDispatcher
from tests.ingestion.fakes import InMemoryIndexingOperationStore

ENDPOINT = "/v1/documents/ingestion-jobs"


class FakeQueue:
    def __init__(self) -> None:
        self.enqueued: list[dict[str, object]] = []

    def enqueue(self, *, payload: dict[str, object], task_id: str) -> None:
        self.enqueued.append({"payload": payload, "task_id": task_id})


def _dispatcher(store: InMemoryIndexingOperationStore | None = None) -> IngestionDispatcher:
    return IngestionDispatcher(
        task_queue=FakeQueue(),
        operation_store=store or InMemoryIndexingOperationStore(),
    )


def _override(dispatcher: IngestionDispatcher) -> None:
    app.dependency_overrides[get_ingestion_dispatcher] = lambda: dispatcher


def _operation(**overrides: object) -> IndexingOperation:
    defaults: dict[str, object] = {
        "operation_id": "ing-1",
        "source_uri": "local://bucket/a.json",
        "command_payload": {"sequence": 0},
        "state": IndexingOperationState.PROCESSING,
    }
    defaults.update(overrides)
    return IndexingOperation(**defaults)


def _patch_status_store(monkeypatch, operation: IndexingOperation | None) -> None:
    """Patch the inspection adapter boundary without connecting to Redis."""

    class FakeStore:
        @classmethod
        def from_settings(cls, settings: object) -> "FakeStore":
            return cls()

        async def get(self, *, operation_id: str) -> IndexingOperation | None:
            return operation

        async def close(self) -> None:
            return None

    monkeypatch.setattr(inspection_module, "RedisIndexingOperationStore", FakeStore)


# --------------------------------------------------------------------------- #
# POST /v1/documents/ingestion-jobs
# --------------------------------------------------------------------------- #
def test_one_markdown_source_is_accepted_with_202():
    _override(_dispatcher())
    try:
        response = TestClient(app).post(ENDPOINT, json={"source_uri": "local://book.md"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 202
    assert response.json()["source_uri"] == "local://book.md"
    assert response.json()["status"] == "queued"
    assert response.json()["ingestion_job_id"]


def test_explicit_default_processing_profile_is_persisted_in_task_payload():
    dispatcher = _dispatcher()
    _override(dispatcher)
    try:
        response = TestClient(app).post(ENDPOINT, json={
            "source_uri": "local://book.md", "processing_profile": "default",
        })
        assert response.status_code == 202
        task = dispatcher._task_queue.enqueued[0]
        assert task["payload"]["processing_profile"] == "default"
    finally:
        app.dependency_overrides.clear()


def test_book_profile_rejects_different_source_before_enqueue():
    dispatcher = _dispatcher()
    _override(dispatcher)
    try:
        response = TestClient(app).post(ENDPOINT, json={
            "source_uri": "local://different.md", "processing_profile": "industrial_networks_llm_v1",
        })
        assert response.status_code == 422
        assert dispatcher._task_queue.enqueued == []
    finally:
        app.dependency_overrides.clear()


def test_the_removed_restore_contract_is_rejected():
    _override(_dispatcher())
    try:
        response = TestClient(app).post(
            ENDPOINT,
            json={
                "tenant_id": "t_test",
                "source_uris": ["local://bucket/a.json"],
                "activation_mode": "restore",
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 422


def test_a_malformed_batch_is_rejected_with_422():
    client = TestClient(app)
    for payload in (
        {"tenant_id": "t_test", "kb_id": "not a kb", "source_uris": ["local://bucket/a.json"]},
        {"tenant_id": "t_test", "kb_id": "kb_test", "source_uris": ["https://bucket/a.json"]},
        {"tenant_id": "t_test", "kb_id": "kb_test", "source_uris": []},
        {
            "tenant_id": "t_test",
            "source_uris": ["local://b/a.json", "local://b/a.json"],
        },
        {"tenant_id": "t_test", "kb_id": "kb_test"},
        {
            "tenant_id": "t_test",
            "source_uris": ["local://b/a.json"],
            "unexpected": 1,
        },
    ):
        assert client.post(ENDPOINT, json=payload).status_code == 422


# --------------------------------------------------------------------------- #
# GET /v1/documents/ingestion-jobs/{id}
# --------------------------------------------------------------------------- #
def test_an_unknown_job_returns_the_404_error_envelope(monkeypatch):
    _patch_status_store(monkeypatch, None)

    response = TestClient(app).get(f"{ENDPOINT}/ing-missing")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_a_known_job_reports_its_durable_progress(monkeypatch):
    _patch_status_store(
        monkeypatch,
        _operation(
            attempt_count=2,
        ),
    )

    response = TestClient(app).get(f"{ENDPOINT}/ing-1")

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "ingestion_job_id": "ing-1",
        "source_uri": "local://bucket/a.json",
        "state": "processing",
        "attempt_count": 2,
        "last_error": None,
        "failure_stage": None,
        "retryable": True,
        "compensation_state": "not_required",
        # Result read-model stays empty until the job completes.
        "chunk_count": None,
        "qdrant_point_count": None,
        "graph_node_count": None,
        "graph_relationship_count": None,
        "steps": [],
        "semantic_progress": None,
    }


def test_a_failed_job_exposes_the_error_class_and_compensation_state(monkeypatch):
    _patch_status_store(
        monkeypatch,
        _operation(
            state=IndexingOperationState.FAILED,
            last_error="EmbeddingInputTooLargeError",
            retryable=False,
            compensation_state=CompensationState.COMPLETED,
            attempt_count=3,
        ),
    )

    body = TestClient(app).get(f"{ENDPOINT}/ing-1").json()

    assert body["state"] == "failed"
    assert body["last_error"] == "EmbeddingInputTooLargeError"
    assert body["retryable"] is False
    assert body["compensation_state"] == "completed"


# --------------------------------------------------------------------------- #
# POST /v1/documents/ingestion-jobs/{id}/retry
# --------------------------------------------------------------------------- #
async def test_a_compensated_failure_can_be_requeued_with_202():
    store = InMemoryIndexingOperationStore()
    await store.create_or_resume(
        operation_id="ing-1",
        source_uri="local://bucket/a.json",
        command_payload={"ingestion_job_id": "ing-1", "source_uri": "local://bucket/a.json"},
    )
    await store.mark_failed(operation_id="ing-1", error=RuntimeError("boom"), retryable=True)
    _override(_dispatcher(store))
    try:
        response = TestClient(app).post(f"{ENDPOINT}/ing-1/retry")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 202
    body = response.json()
    assert body["ingestion_job_id"] == "ing-1"
    assert body["source_uri"] == "local://bucket/a.json"
    assert body["status"] == "queued"


def test_retrying_a_job_that_is_not_eligible_returns_the_422_error_envelope():
    _override(_dispatcher())
    try:
        response = TestClient(app).post(f"{ENDPOINT}/ing-missing/retry")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert "fully compensated" in error["message"]
