import pytest

from packages.modules.ingestion.domain.indexing import IndexedChunk, IndexingBundle
from packages.modules.ingestion.services.indexing.index_point_builder import IndexPointBuilder


def _chunk(
    chunk_id: str = "chunk-1",
    *,
    dense_vector: tuple[float, ...] = (0.1, 0.2),
    metadata: dict[str, object] | None = None,
    previous_chunk_id: str | None = None,
    next_chunk_id: str | None = None,
) -> IndexedChunk:
    return IndexedChunk(
        chunk_id=chunk_id,
        qdrant_point_id=f"point-{chunk_id}",
        source_text=f"source {chunk_id}",
        search_text=f"search {chunk_id}",
        dense_vector=dense_vector,
        sparse_text=f"search {chunk_id}",
        metadata={"ordinal": 0, "token_count": 11} if metadata is None else metadata,
        previous_chunk_id=previous_chunk_id,
        next_chunk_id=next_chunk_id,
    )


def _bundle(*chunks: IndexedChunk) -> IndexingBundle:
    return IndexingBundle(
        document_id="doc-1",
        strategy="markdown-block-router-v1",
        chunks=chunks,
    )


def test_build_returns_one_point_per_chunk_preserving_order():
    bundle = _bundle(_chunk("a"), _chunk("b"), _chunk("c"))

    points = IndexPointBuilder().build(bundle)

    assert [point.id for point in points] == ["point-a", "point-b", "point-c"]


def test_payload_carries_bundle_identity_and_chunk_topology():
    chunk = _chunk("a", previous_chunk_id="z", next_chunk_id="b")

    point = IndexPointBuilder().build(_bundle(chunk))[0]

    assert point.payload["chunk_id"] == "a"
    assert point.payload["source_text"] == "source a"
    assert point.payload["search_text"] == "search a"
    assert point.payload["previous_chunk_id"] == "z"
    assert point.payload["next_chunk_id"] == "b"
    assert (
        not {
            "tenant_id",
            "kb_id",
            "document_id",
            "schema_version",
            "normalization_version",
            "indexing_strategy",
        }
        & point.payload.keys()
    )


def test_payload_preserves_chunk_metadata_and_lifts_token_count():
    chunk = _chunk("a", metadata={"ordinal": 4, "token_count": 42, "heading_path": ["Root"]})

    point = IndexPointBuilder().build(_bundle(chunk))[0]

    assert point.payload["ordinal"] == 4
    assert point.payload["heading_path"] == ["Root"]
    # token_count is promoted out of metadata so Qdrant filters can use it directly.
    assert point.payload["token_count"] == 42


def test_missing_token_count_metadata_becomes_none_rather_than_an_error():
    point = IndexPointBuilder().build(_bundle(_chunk("a", metadata={})))[0]

    assert point.payload["token_count"] is None


def test_as_dict_emits_named_dense_and_bm25_vectors():
    chunk = _chunk("a", dense_vector=(0.5, 0.25))

    payload = IndexPointBuilder().build(_bundle(chunk))[0].as_dict()

    assert payload["id"] == "point-a"
    assert payload["vector"] == {
        "dense": [0.5, 0.25],
        "bm25": {"text": "search a", "model": "qdrant/bm25"},
    }
    assert payload["payload"]["chunk_id"] == "a"


def test_empty_dense_vector_is_rejected():
    with pytest.raises(ValueError) as info:
        IndexPointBuilder().build(_bundle(_chunk("a", dense_vector=())))

    assert "dense vector must not be empty" in str(info.value)


def test_empty_bundle_produces_no_points():
    assert IndexPointBuilder().build(_bundle()) == ()


def test_payload_allowlist_blocks_arbitrary_and_removed_metadata():
    metadata = {
        "tenant_id": "old",
        "kb_id": "old",
        "document_id": "old",
        "schema_version": "1",
        "normalization_version": "1",
        "unexpected": {"data": 1},
        "source_uri": "local://bucket/a",
        "ingestion_job_id": "job",
    }
    payload = IndexPointBuilder().build(_bundle(_chunk(metadata=metadata)))[0].payload
    assert set(payload) == {
        "ordinal",
        "heading_path",
        "source_uri",
        "ingestion_job_id",
        "chunk_id",
        "token_count",
        "source_text",
        "search_text",
        "previous_chunk_id",
        "next_chunk_id",
        "chunking_strategy",
        "start_offset",
        "end_offset",
        "content_type",
        "provenance",
        "context_prefix",
        "source_span_text",
    }
    assert payload["source_uri"] == "local://bucket/a"
    assert payload["ingestion_job_id"] == "job"
