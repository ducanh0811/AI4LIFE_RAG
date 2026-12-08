import json

import pytest

from packages.llm_json import JsonLLMResult
from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.domain.chunking import NormalizedText
from packages.modules.ingestion.services.chunking.book_chunker import BookSemanticChunker
from packages.modules.ingestion.services.indexing.bundle_builder import IndexingBundleBuilder
from packages.modules.ingestion.services.indexing.graph_projection_builder import (
    GraphProjectionBuilder,
)
from packages.modules.ingestion.services.indexing.index_point_builder import IndexPointBuilder
from packages.modules.ingestion.services.search_enrichment.contextual import ContextualEnricher
from tests.ingestion.fakes import MockDenseEncoder
from tests.ingestion.test_book_chunker import WholeSection


class MetadataClient:
    def __init__(self, *, summary="Nội dung mô tả truyền thông.", bad_evidence=False):
        self.messages = []
        self.summary = summary
        self.bad_evidence = bad_evidence

    async def complete_json(self, *, messages, schema, validator=None):
        self.messages.append(messages)
        content = json.loads(messages[1]["content"])
        ids = content["allowed_unit_ids"]
        output = schema.model_validate(dict(
            title="Khái niệm mạng", summary=self.summary,
            keywords=["mạng", "truyền thông", "dữ liệu"],
            evidence_unit_ids=[999999] if self.bad_evidence else [ids[0]],
        ))
        if validator:
            validator(output)
        return JsonLLMResult(output, None, "fixture-model", 1)


async def prepared_input(*, sentences=8, hard=90):
    document = NormalizedText(text="# Mạng\n" + " ".join(
        f"Câu {i} mô tả dữ liệu truyền giữa các trạm trong mạng." for i in range(sentences)
    ), metadata={"source_uri": "local://book.md", "ingestion_job_id": "job-1"})
    settings = Settings(_env_file=None, chunk_target_tokens=min(500 if hard > 90 else 50, hard),
                        chunk_soft_max_tokens=min(700 if hard > 90 else 70, hard), chunk_hard_max_tokens=hard,
                        chunk_min_tokens=10)
    chunker = BookSemanticChunker(sectioner=WholeSection(), settings=settings)
    result = await chunker.chunk(document)
    return document, chunker.source_map, result, settings


async def test_each_final_chunk_has_own_grounded_metadata_and_immutable_source():
    document, source, chunks, settings = await prepared_input()
    client = MetadataClient()
    result = await ContextualEnricher(client=client, settings=settings).enrich(
        document=document, source=source, chunking=chunks,
    )
    assert len(client.messages) == len(chunks.chunks) > 1
    assert [d.id for d in result.search_documents] == [c.id for c in chunks.chunks]
    for item, chunk in zip(result.search_documents, chunks.chunks, strict=True):
        assert item.source_text == chunk.text == document.text[chunk.start_offset:chunk.end_offset]
        assert "Nội dung mô tả truyền thông." in item.search_text
        assert "dữ liệu" in item.search_text
        assert item.metadata["enrichment"]["model"] == "fixture-model"
        assert item.metadata["enrichment"]["status"] == "completed"
        assert item.metadata["semantic_section"]["summary"] == "Giới thiệu truyền dữ liệu."
        assert item.metadata["search_token_count"] <= 1200


async def test_exact_prose_section_reuses_its_grounded_metadata_without_a_duplicate_llm_call():
    document, source, chunks, settings = await prepared_input(sentences=1)
    client = MetadataClient()
    result = await ContextualEnricher(client=client, settings=settings, reuse_section_metadata=True).enrich(
        document=document, source=source, chunking=chunks)
    assert not client.messages
    assert result.chunking.chunks[0].text == chunks.chunks[0].text
    assert result.search_documents[0].metadata['summary'] == 'Giới thiệu truyền dữ liệu.'


def test_generated_title_is_shortened_without_rejecting_other_grounded_metadata():
    from packages.modules.ingestion.services.search_enrichment.contextual import ChunkMetadata

    title = ' '.join(f'word{i}' for i in range(15))
    value = ChunkMetadata(title=title, summary='A short summary.', keywords=['a','b','c'], evidence_unit_ids=[1])
    assert len(value.title.split()) == 12
    assert value.summary == 'A short summary.'


async def test_enrichment_metadata_reaches_dense_sparse_qdrant_and_graph():
    document, source, chunks, settings = await prepared_input()
    result = await ContextualEnricher(client=MetadataClient(), settings=settings).enrich(
        document=document, source=source, chunking=chunks,
    )
    encoder = MockDenseEncoder()
    bundle = IndexingBundleBuilder().build(
        section_tree=result.chunking.section_tree,
        search_documents=result.search_documents, dense_encoder=encoder,
    )
    points = IndexPointBuilder().build(bundle)
    graph = GraphProjectionBuilder().build(bundle, operation_id="job-1")
    for point, indexed, doc in zip(points, bundle.chunks, result.search_documents, strict=True):
        assert indexed.search_text == indexed.sparse_text == point.sparse_text == doc.search_text
        assert indexed.source_text == doc.source_text
        assert point.payload["enrichment"]["summary"] == doc.metadata["summary"]
        assert point.payload["source_hash"] == source.source_hash
        assert point.payload["sentence_ids"]
    graph_chunks = [node for node in graph.nodes if node.label == "Chunk"]
    assert graph_chunks[0].properties["summary"] == result.search_documents[0].metadata["summary"]
    assert graph_chunks[0].properties["keywords"] == ["mạng", "truyền thông", "dữ liệu"]
    assert "enrichment" not in graph_chunks[0].properties


async def test_enriched_budget_resplits_and_regenerates():
    document, source, chunks, settings = await prepared_input(sentences=6, hard=900)
    assert len(chunks.chunks) == 1
    client = MetadataClient()
    result = await ContextualEnricher(
        client=client, settings=settings, max_search_tokens=100,
    ).enrich(document=document, source=source, chunking=chunks)
    assert len(result.chunking.chunks) > 1
    assert result.stats["resplit_rounds"] >= 1
    assert len(client.messages) > len(result.search_documents)
    assert all(doc.metadata["search_token_count"] <= 100 for doc in result.search_documents)
    assert [i for c in result.chunking.chunks for i in c.metadata["sentence_ids"]] == list(range(1, 7))


async def test_second_resplit_failure_is_explicit():
    document, source, chunks, settings = await prepared_input(sentences=2, hard=900)
    client = MetadataClient(summary="Nội dung " * 80 + ".")
    with pytest.raises(ValueError, match="after 2 resplits"):
        await ContextualEnricher(client=client, settings=settings, max_search_tokens=80).enrich(
            document=document, source=source, chunking=chunks,
        )


async def test_enrichment_never_changes_chunk_id_for_same_source_ranges():
    document, source, chunks, settings = await prepared_input()
    a = await ContextualEnricher(client=MetadataClient(), settings=settings).enrich(
        document=document, source=source, chunking=chunks,
    )
    b = await ContextualEnricher(
        client=MetadataClient(summary="Một mô tả khác về mạng."), settings=settings,
    ).enrich(document=document, source=source, chunking=chunks)
    assert [doc.id for doc in a.search_documents] == [doc.id for doc in b.search_documents]
    assert a.search_documents[0].search_text != b.search_documents[0].search_text


async def test_evidence_outside_supplied_context_is_rejected():
    document, source, chunks, settings = await prepared_input()
    with pytest.raises(ValueError, match="evidence"):
        await ContextualEnricher(
            client=MetadataClient(bad_evidence=True), settings=settings,
        ).enrich(document=document, source=source, chunking=chunks)


async def test_three_sentence_summary_is_rejected():
    document, source, chunks, settings = await prepared_input()
    with pytest.raises(ValueError, match="summary"):
        await ContextualEnricher(
            client=MetadataClient(summary="Câu một. Câu hai. Câu ba."), settings=settings,
        ).enrich(document=document, source=source, chunking=chunks)


async def test_pending_protected_section_gets_real_metadata_from_fragments():
    document, source, chunks, settings = await prepared_input()
    from dataclasses import replace

    pending_chunks = tuple(replace(c, metadata={**c.metadata, "semantic_section": {
        **c.metadata["semantic_section"], "metadata_status": "pending",
    }}) for c in chunks.chunks)
    tree = chunks.section_tree
    for section in tree.iter_sections():
        section.content_chunks[:] = [pending_chunks[c.ordinal] for c in section.content_chunks]
    pending = replace(chunks, chunks=pending_chunks)
    client = MetadataClient()
    result = await ContextualEnricher(client=client, settings=settings).enrich(
        document=document, source=source, chunking=pending,
    )
    assert len(client.messages) > len(pending.chunks)
    assert all(d.metadata["semantic_section"]["metadata_status"] == "generated"
               for d in result.search_documents)
    assert any(json.loads(m[1]["content"])["task"] == "section_context" for m in client.messages)


async def test_table_fragments_keep_synthetic_headers_and_original_source_span():
    document = NormalizedText(text="# Mạng\n| Tên | Giá trị |\n| --- | --- |\n" + "".join(
        f"| Mạng {i} | Truyền dữ liệu {i} |\n" for i in range(35)
    ))
    settings = Settings(_env_file=None, chunk_target_tokens=50, chunk_soft_max_tokens=70,
                        chunk_hard_max_tokens=90, chunk_min_tokens=10)
    chunker = BookSemanticChunker(sectioner=WholeSection(), settings=settings)
    chunking = await chunker.chunk(document)
    result = await ContextualEnricher(client=MetadataClient(), settings=settings).enrich(
        document=document, source=chunker.source_map, chunking=chunking,
    )
    assert len(result.search_documents) > 1
    for doc, chunk in zip(result.search_documents, result.chunking.chunks, strict=True):
        assert doc.source_text.startswith("| Tên | Giá trị |")
        assert doc.metadata["source_span_text"] == document.text[chunk.start_offset:chunk.end_offset]
        assert doc.metadata["enrichment"]["status"] == "completed"
