import json

import pytest

from packages.modules.ingestion.domain.indexing import IndexedChunk, IndexingBundle
from packages.modules.ingestion.services.indexing.graph_projection_builder import (
    GraphProjectionBuilder,
)


def _chunk(
    chunk_id: str,
    *,
    metadata: dict[str, object] | None = None,
    parent_chunk_id: str | None = None,
    next_chunk_id: str | None = None,
) -> IndexedChunk:
    return IndexedChunk(
        chunk_id=chunk_id,
        qdrant_point_id=f"point-{chunk_id}",
        source_text=f"source {chunk_id}",
        search_text=f"search {chunk_id}",
        dense_vector=(0.1,),
        sparse_text=f"search {chunk_id}",
        metadata={"ordinal": 0, "token_count": 5} if metadata is None else metadata,
        parent_chunk_id=parent_chunk_id,
        ancestor_chunk_ids=(),
        child_chunk_ids=(),
        previous_chunk_id=None,
        next_chunk_id=next_chunk_id,
    )


def _bundle(*chunks: IndexedChunk) -> IndexingBundle:
    return IndexingBundle(
        document_id="doc-1",
        strategy="markdown-block-router-v1",
        chunks=chunks,
        tenant_id="tenant-a",
        kb_id="kb_test",
    )


def _build(*chunks: IndexedChunk):
    return GraphProjectionBuilder().build(_bundle(*chunks), operation_id="ing-1")


def test_projection_emits_tenant_kb_document_and_chunk_nodes():
    projection = _build(_chunk("a"), _chunk("b"))

    nodes = {node.id: node for node in projection.nodes}
    assert set(nodes) == {
        "tenant:tenant-a",
        "kb:tenant-a:kb_test",
        "document:tenant-a:kb_test:doc-1",
        "chunk:tenant-a:kb_test:doc-1:a",
        "chunk:tenant-a:kb_test:doc-1:b",
    }
    assert nodes["tenant:tenant-a"].label == "Tenant"
    assert nodes["kb:tenant-a:kb_test"].label == "Kb"
    assert nodes["document:tenant-a:kb_test:doc-1"].label == "Document"
    assert nodes["chunk:tenant-a:kb_test:doc-1:a"].label == "Chunk"


def test_document_contains_every_chunk_without_version_tracking():
    projection = _build(_chunk("a"), _chunk("b"))

    contains = [rel for rel in projection.relationships if rel.type == "CONTAINS"]
    assert {rel.target_id for rel in contains} == {
        "chunk:tenant-a:kb_test:doc-1:a",
        "chunk:tenant-a:kb_test:doc-1:b",
    }
    assert all(rel.source_id == "document:tenant-a:kb_test:doc-1" for rel in contains)

    assert not [rel for rel in projection.relationships if rel.type == "TRACKS_DOCUMENT"]
    has_document = next(rel for rel in projection.relationships if rel.type == "HAS_DOCUMENT")
    assert has_document.source_id == "kb:tenant-a:kb_test"
    assert has_document.target_id == "document:tenant-a:kb_test:doc-1"
    assert "status" not in has_document.properties
    assert "version_sequence" not in has_document.properties


def test_next_and_child_hierarchy_edges_are_emitted():
    projection = _build(_chunk("a", next_chunk_id="b"), _chunk("b", parent_chunk_id="a"))

    next_edges = [rel for rel in projection.relationships if rel.type == "NEXT"]
    assert [(rel.source_id, rel.target_id) for rel in next_edges] == [
        ("chunk:tenant-a:kb_test:doc-1:a", "chunk:tenant-a:kb_test:doc-1:b")
    ]
    assert [
        (rel.source_id, rel.target_id) for rel in projection.relationships if rel.type == "CHILD_OF"
    ] == [("chunk:tenant-a:kb_test:doc-1:b", "chunk:tenant-a:kb_test:doc-1:a")]
    child = next(node for node in projection.nodes if node.id.endswith(":b"))
    assert child.properties["parent_chunk_id"] == "a"


def test_chunk_node_exposes_qdrant_point_id_and_lifted_metadata():
    chunk = _chunk("a", metadata={"ordinal": 3, "token_count": 21, "title": "Root"})

    projection = _build(chunk)

    node = next(node for node in projection.nodes if node.id == "chunk:tenant-a:kb_test:doc-1:a")
    assert node.properties["qdrant_point_id"] == "point-a"
    assert node.properties["ordinal"] == 3
    assert node.properties["token_count"] == 21
    assert node.properties["title"] == "Root"
    assert node.properties["graph_projection_strategy"] == "neo4j-graph-projection-v1"


def test_provenance_is_serialised_because_neo4j_has_no_map_property():
    provenance = {"block_index": 2, "source": "markdown"}
    chunk = _chunk("a", metadata={"ordinal": 0, "provenance": provenance})

    projection = _build(chunk)

    node = next(node for node in projection.nodes if node.id == "chunk:tenant-a:kb_test:doc-1:a")
    assert "provenance" not in node.properties
    assert node.properties["provenance_json"] == json.dumps(
        provenance, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )


def test_unserialisable_provenance_is_rejected():
    chunk = _chunk("a", metadata={"provenance": {"bad": object()}})

    with pytest.raises(ValueError) as info:
        _build(chunk)

    assert "provenance must be JSON-serializable" in str(info.value)


def test_document_node_keeps_shared_metadata_but_cannot_spoof_scope():
    shared = {"tenant_id": "t1", "language": "vi"}
    first = _chunk("a", metadata={**shared, "ordinal": 0})
    second = _chunk("b", metadata={**shared, "ordinal": 1})

    projection = _build(first, second)

    document = next(node for node in projection.nodes if node.label == "Document")
    assert document.properties["tenant_id"] == "tenant-a"
    assert document.properties["kb_id"] == "kb_test"
    assert document.properties["language"] == "vi"
    # ordinal differs per chunk, so it must not be promoted to the document.
    assert "ordinal" not in document.properties


def test_duplicate_chunk_ids_are_rejected():
    with pytest.raises(ValueError) as info:
        _build(_chunk("a"), _chunk("a"))

    assert "chunk IDs must be unique" in str(info.value)


def test_dangling_next_reference_is_rejected():
    with pytest.raises(ValueError) as info:
        _build(_chunk("a", next_chunk_id="missing"))
    assert "next_chunk_id must reference a chunk in the same bundle" in str(info.value)


def test_as_dict_shape_is_adapter_ready():
    payload = _build(_chunk("a")).as_dict()

    assert set(payload) == {"nodes", "relationships"}
    assert payload["nodes"][0]["id"] == "tenant:tenant-a"
    assert payload["relationships"][0]["type"] == "HAS_KB"
    assert set(payload["relationships"][0]) == {"type", "from", "to", "properties"}
