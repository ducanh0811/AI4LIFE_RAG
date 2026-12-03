from packages.modules.ingestion.integrations.neo4j import Neo4jGraphAdapter
from tests.ingestion.test_graph_projection_builder import _build, _chunk


class Transaction:
    def __init__(self):
        self.calls = []

    def run(self, query, **parameters):
        self.calls.append((query, parameters))
        return self

    def consume(self):
        return None


def test_replacement_clears_only_the_document_graph_before_writing_topology():
    transaction = Transaction()
    projection = _build(_chunk("a", next_chunk_id="b"), _chunk("b", parent_chunk_id="a"))
    Neo4jGraphAdapter._upsert_transaction(
        transaction,
        Neo4jGraphAdapter._nodes_by_label(projection.nodes),
        Neo4jGraphAdapter._relationships_by_type(projection.relationships),
    )
    query, parameters = transaction.calls[0]
    assert "DETACH DELETE" in query
    assert "node:Document OR node:Chunk" in query
    assert parameters == {
        "tenant_id": "tenant-a",
        "kb_id": "kb_test",
        "document_id": "doc-1",
        "operation_id": None,
    }
    assert "tenant_id: $tenant_id" in query
    assert "kb_id: $kb_id" in query
    assert "document_id: $document_id" in query
    writes = " ".join(query for query, _ in transaction.calls[1:])
    for relationship in ("HAS_KB", "HAS_DOCUMENT", "CONTAINS", "NEXT", "CHILD_OF"):
        assert relationship in writes


def test_compensation_uses_document_scope_and_ingestion_job_ownership():
    transaction = Transaction()
    Neo4jGraphAdapter._delete_document_transaction(
        transaction,
        "tenant",
        "kb",
        "doc",
        "job-failed",
    )
    query, parameters = transaction.calls[0]
    assert parameters == {
        "tenant_id": "tenant",
        "kb_id": "kb",
        "document_id": "doc",
        "operation_id": "job-failed",
    }
    assert "node.operation_id = $operation_id" in query
    assert "node:Document OR node:Chunk" in query
