import pytest

from packages.modules.ingestion.domain.indexing import IndexedChunk, IndexingBundle
from packages.modules.ingestion.services.indexing.graph_projection_builder import (
    GraphProjectionBuilder,
)


def _chunk(
    chunk_id: str,
    *,
    metadata: dict[str, object] | None = None,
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
        previous_chunk_id=None,
        next_chunk_id=next_chunk_id,
    )


def _bundle(*chunks: IndexedChunk) -> IndexingBundle:
    return IndexingBundle(
        document_id="doc-1",
        strategy="markdown-block-router-v1",
        chunks=chunks,
    )


def _build(*chunks: IndexedChunk):
    return GraphProjectionBuilder().build(_bundle(*chunks), operation_id="ing-1")


def test_projection_has_only_current_document_and_chunk_nodes():
    projection = _build(_chunk("a"), _chunk("b"))
    assert {(node.id, node.label) for node in projection.nodes} == {
        ("document", "Document"),
        ("chunk:a", "Chunk"),
        ("chunk:b", "Chunk"),
    }
    assert all(node.properties["operation_id"] == "ing-1" for node in projection.nodes)
    assert {(edge.source_id, edge.target_id, edge.type) for edge in projection.relationships} == {
        ("document", "chunk:a", "CONTAINS"),
        ("document", "chunk:b", "CONTAINS"),
    }


def test_only_next_edges_are_emitted():
    projection = _build(_chunk("a", next_chunk_id="b"), _chunk("b"))
    assert {
        (edge.source_id, edge.target_id, edge.type)
        for edge in projection.relationships
        if edge.type != "CONTAINS"
    } == {("chunk:a", "chunk:b", "NEXT")}


def test_graph_properties_allow_only_source_and_structural_metadata():
    metadata = {
        "tenant_id": "old",
        "kb_id": "old",
        "document_id": "old",
        "normalization_version": "1",
        "schema_version": "1",
        "language": "vi",
        "provenance": {"anything": 1},
        "source_uri": "local://bucket/a",
        "ingestion_job_id": "ing-1",
        "ordinal": 3,
        "token_count": 21,
    }
    projection = _build(_chunk("a", metadata=metadata))
    for node in projection.nodes:
        assert (
            not {
                "tenant_id",
                "kb_id",
                "document_id",
                "normalization_version",
                "schema_version",
                "language",
                "provenance",
                "provenance_json",
            }
            & node.properties.keys()
        )
        assert node.properties["source_uri"] == "local://bucket/a"
    assert projection.nodes[1].properties["ordinal"] == 3
    assert projection.nodes[1].properties["token_count"] == 21


def test_duplicate_chunk_ids_are_rejected():
    with pytest.raises(ValueError, match="chunk IDs must be unique"):
        _build(_chunk("a"), _chunk("a"))


def test_dangling_next_reference_is_rejected():
    with pytest.raises(ValueError, match="next_chunk_id must reference a chunk in the same bundle"):
        _build(_chunk("a", next_chunk_id="missing"))


def test_as_dict_shape_is_adapter_ready():
    payload = _build(_chunk("a")).as_dict()
    assert set(payload) == {"nodes", "relationships"}
    assert payload["nodes"][0]["id"] == "document"
    assert payload["relationships"][0]["type"] == "CONTAINS"
    assert set(payload["relationships"][0]) == {"type", "from", "to", "properties"}
