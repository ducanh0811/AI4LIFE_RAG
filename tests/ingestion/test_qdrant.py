from __future__ import annotations

from types import SimpleNamespace

import pytest

from packages.modules.ingestion.integrations.qdrant import QdrantVectorAdapter


class _Client:
    def __init__(self, *, failing_fields: set[str] | None = None) -> None:
        self.failing_fields = failing_fields or set()
        self.indexed_fields: list[str] = []

    def collection_exists(self, collection_name: str) -> bool:
        return False

    def create_collection(self, **kwargs) -> None:  # noqa: ANN003
        return None

    def get_collection(self, collection_name: str):  # noqa: ANN201
        return SimpleNamespace(payload_schema={})

    def create_payload_index(self, *, field_name: str, **kwargs) -> None:  # noqa: ANN003
        self.indexed_fields.append(field_name)
        if field_name in self.failing_fields:
            raise RuntimeError(f"cannot index {field_name}")


def test_optional_index_failure_does_not_block_collection_setup() -> None:
    client = _Client(failing_fields={"chunk_id", "token_count"})

    QdrantVectorAdapter(client=client, collection_name="tenant-1").ensure_collection(3)

    assert "chunk_id" in client.indexed_fields
    assert "token_count" in client.indexed_fields


def test_required_payload_index_failure_remains_fatal() -> None:
    client = _Client(failing_fields={"ingestion_job_id"})

    with pytest.raises(RuntimeError, match="cannot index ingestion_job_id"):
        QdrantVectorAdapter(client=client, collection_name="tenant-1").ensure_collection(3)


class DocumentClient:
    """Model the server's payload filters to exercise replacement and rollback."""

    def __init__(self):
        self.points = {}

    def collection_exists(self, collection_name):
        return True

    def delete(self, *, collection_name, points_selector, wait):
        conditions = points_selector.filter.must
        for point_id, payload in list(self.points.items()):
            if all(payload.get(condition.key) == condition.match.value for condition in conditions):
                del self.points[point_id]

    def upsert(self, *, collection_name, points, wait):
        self.points.update({point.id: point.payload for point in points})


def _point(point_id, *, job="job-new"):
    from packages.modules.ingestion.services.indexing.index_point_builder import IndexPoint

    return IndexPoint(
        id=point_id,
        dense_vector=(0.1,),
        sparse_text="body",
        payload={"ingestion_job_id": job},
    )


def test_replacement_removes_all_previous_points_in_configured_collection(monkeypatch):
    client = DocumentClient()
    client.points = {"obsolete": _point("obsolete", job="old").payload, "another": _point("another").payload}
    adapter = QdrantVectorAdapter(client=client, collection_name="document_chunks", batch_size=1)
    monkeypatch.setattr(adapter, "ensure_collection", lambda dimension: None)
    adapter.upsert((_point("new-a"), _point("new-b")))
    assert set(client.points) == {"new-a", "new-b"}
    adapter.upsert((_point("replacement"),))
    assert set(client.points) == {"replacement"}


def test_compensation_cannot_delete_points_written_by_a_newer_job():
    client = DocumentClient()
    client.points = {"ours": _point("ours", job="failed").payload, "newer": _point("newer", job="newer").payload}
    adapter = QdrantVectorAdapter(client=client, collection_name="document_chunks")
    adapter.delete_document(operation_id="failed")
    assert set(client.points) == {"newer"}
