from uuid import NAMESPACE_URL, UUID, uuid5

import pytest

from packages.modules.ingestion.domain.chunking import SectionNode, SectionTree, TextChunk
from packages.modules.ingestion.domain.search import SearchDocument
from packages.modules.ingestion.services.indexing.bundle_builder import IndexingBundleBuilder
from tests.ingestion.fakes import MockDenseEncoder


def _chunk(chunk_id: str, ordinal: int) -> TextChunk:
    return TextChunk(
        id=chunk_id,
        ordinal=ordinal,
        text=f"body {chunk_id}",
        start_offset=0,
        end_offset=10,
        heading_path=("Root",),
        strategy="markdown-block-router-v1",
        metadata={"token_count": 5},
        parent_section_id="s1",
    )


def _tree(*chunks: TextChunk, document_id: str = "doc-1") -> SectionTree:
    section = SectionNode(id="s1", title="Root", level=1, heading_path=("Root",), parent_id=None)
    section.content_chunks = list(chunks)
    return SectionTree(
        document_id=document_id,
        strategy="markdown-block-router-v1",
        roots=[section],
    )


def _document(chunk: TextChunk) -> SearchDocument:
    return SearchDocument(
        id=chunk.id,
        source_text=chunk.text,
        search_text=f"Root\n\n{chunk.text}",
        metadata={"ordinal": chunk.ordinal, "token_count": 5},
    )


def _build(tree: SectionTree, documents: list[SearchDocument], **kwargs: object):
    return IndexingBundleBuilder().build(
        section_tree=tree,
        search_documents=documents,
        dense_encoder=MockDenseEncoder(dimension=4),
        **kwargs,
    )


def test_bundle_carries_document_identity_and_one_chunk_per_search_document():
    first, second = _chunk("a", 0), _chunk("b", 1)
    tree = _tree(first, second)

    bundle = _build(tree, [_document(first), _document(second)], kb_id="kb_test")

    assert bundle.document_id == "doc-1"
    assert bundle.strategy == "markdown-block-router-v1"
    assert bundle.kb_id == "kb_test"
    assert [chunk.chunk_id for chunk in bundle.chunks] == ["a", "b"]


def test_kb_id_defaults_to_the_shared_collection_name():
    chunk = _chunk("a", 0)

    bundle = _build(_tree(chunk), [_document(chunk)])

    assert bundle.kb_id == "document_chunks"


def test_chunks_are_ordered_by_ordinal_regardless_of_input_order():
    first, second, third = _chunk("a", 0), _chunk("b", 1), _chunk("c", 2)
    tree = _tree(third, first, second)

    bundle = _build(tree, [_document(third), _document(first), _document(second)])

    assert [chunk.chunk_id for chunk in bundle.chunks] == ["a", "b", "c"]


def test_neighbour_links_follow_ordinal_order_and_terminate_at_the_edges():
    first, second, third = _chunk("a", 0), _chunk("b", 1), _chunk("c", 2)
    documents = [_document(first), _document(second), _document(third)]

    chunks = _build(_tree(first, second, third), documents).chunks

    assert (chunks[0].previous_chunk_id, chunks[0].next_chunk_id) == (None, "b")
    assert (chunks[1].previous_chunk_id, chunks[1].next_chunk_id) == ("a", "c")
    assert (chunks[2].previous_chunk_id, chunks[2].next_chunk_id) == ("b", None)


def test_qdrant_point_id_is_a_deterministic_uuid5_of_document_and_chunk():
    chunk = _chunk("a", 0)

    bundle = _build(_tree(chunk), [_document(chunk)], tenant_id="t_e2e", kb_id="kb_e2e")
    again = _build(_tree(chunk), [_document(chunk)], tenant_id="t_e2e", kb_id="kb_e2e")

    point_id = bundle.chunks[0].qdrant_point_id
    assert point_id == str(uuid5(NAMESPACE_URL, "novodan:t_e2e:kb_e2e:doc-1:a"))
    assert UUID(point_id).version == 5
    assert point_id == again.chunks[0].qdrant_point_id


def test_point_id_changes_with_the_document_identity():
    chunk = _chunk("a", 0)

    first = _build(_tree(chunk), [_document(chunk)])
    second = _build(_tree(chunk, document_id="doc-2"), [_document(chunk)])

    assert first.chunks[0].qdrant_point_id != second.chunks[0].qdrant_point_id


def test_search_text_is_encoded_and_reused_as_the_sparse_text():
    chunk = _chunk("a", 0)
    document = _document(chunk)

    indexed = _build(_tree(chunk), [document]).chunks[0]

    assert indexed.source_text == document.source_text
    assert indexed.search_text == document.search_text
    assert indexed.sparse_text == document.search_text
    assert indexed.dense_vector == (0.125, 0.125, 0.125, 0.125)
    assert indexed.metadata == document.metadata


def test_chunk_to_chunk_hierarchy_stays_empty_in_this_phase():
    chunk = _chunk("a", 0)

    indexed = _build(_tree(chunk), [_document(chunk)]).chunks[0]

    assert indexed.parent_chunk_id is None
    assert indexed.ancestor_chunk_ids == ()
    assert indexed.child_chunk_ids == ()


def test_search_documents_must_match_the_section_tree_chunk_ids():
    tree = _tree(_chunk("a", 0))
    stranger = _document(_chunk("other", 0))

    with pytest.raises(ValueError) as info:
        _build(tree, [stranger])

    assert "must match SectionTree chunk IDs exactly" in str(info.value)


def test_duplicate_search_document_ids_are_rejected():
    chunk = _chunk("a", 0)

    with pytest.raises(ValueError) as info:
        _build(_tree(chunk), [_document(chunk), _document(chunk)])

    assert "search document IDs must be unique" in str(info.value)


def test_encoder_returning_the_wrong_vector_count_is_rejected():
    chunk_a, chunk_b = _chunk("a", 0), _chunk("b", 1)

    class ShortEncoder:
        def encode_many(self, texts):
            return ((0.1,),)  # one vector for two inputs

    with pytest.raises(ValueError) as info:
        IndexingBundleBuilder().build(
            section_tree=_tree(chunk_a, chunk_b),
            search_documents=[_document(chunk_a), _document(chunk_b)],
            dense_encoder=ShortEncoder(),
        )

    assert "one vector per search document" in str(info.value)


def test_configured_batcher_is_used_instead_of_the_encoder_directly():
    chunk = _chunk("a", 0)
    calls: list[tuple[str, ...]] = []

    class RecordingBatcher:
        def encode_many(self, *, texts, dense_encoder):
            calls.append(tuple(texts))
            return dense_encoder.encode_many(texts)

    bundle = IndexingBundleBuilder(embedding_batcher=RecordingBatcher()).build(
        section_tree=_tree(chunk),
        search_documents=[_document(chunk)],
        dense_encoder=MockDenseEncoder(dimension=4),
    )

    assert calls == [("Root\n\nbody a",)]
    assert len(bundle.chunks) == 1


def test_empty_document_yields_an_empty_bundle():
    bundle = _build(_tree(), [])

    assert bundle.chunks == ()
