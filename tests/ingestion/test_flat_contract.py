from dataclasses import fields

from packages.modules.ingestion.domain.indexing import IndexedChunk
from packages.modules.ingestion.services.indexing.index_point_builder import IndexPointBuilder
from tests.ingestion.test_graph_projection_builder import _build, _bundle, _chunk


def test_chunk_contract_has_no_hierarchy():
    names = {item.name for item in fields(IndexedChunk)}
    assert not {"parent_chunk_id", "ancestor_chunk_ids", "child_chunk_ids"} & names


def test_projection_has_only_next_edges_and_payload_keeps_strategy_offsets():
    chunk = _chunk(
        "a",
        next_chunk_id="b",
        metadata={
            "ordinal": 0,
            "chunking_strategy": "markdown-prose-v1",
            "start_offset": 0,
            "end_offset": 5,
            "content_type": "prose",
        },
    )
    graph = _build(chunk, _chunk("b"))
    assert [edge.type for edge in graph.relationships if edge.type != "CONTAINS"] == ["NEXT"]
    assert all("parent_chunk_id" not in node.properties for node in graph.nodes)
    payload = IndexPointBuilder().build(_bundle(chunk))[0].payload
    assert payload["chunking_strategy"] == "markdown-prose-v1"
    assert payload["start_offset"] == 0
    assert payload["end_offset"] == 5
    assert payload["content_type"] == "prose"
    assert not {"parent_chunk_id", "ancestor_chunk_ids", "child_chunk_ids"} & payload.keys()
