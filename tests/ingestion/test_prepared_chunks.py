from hashlib import sha256

import pytest

from packages.modules.ingestion.api.schemas import NormalizedDocumentRequest
from packages.modules.ingestion.integrations.artifacts import IngestionArtifacts
from packages.modules.ingestion.services.indexing.job_processor import IngestionJobProcessor
from tests.ingestion.fakes import InMemoryIndexingOperationStore, MockDenseEncoder
from tests.ingestion.test_job_processor import (
    FakeGraphWriter,
    FakeReader,
    FakeVectorWriter,
    _command,
)


def prepared_payload():
    text = "<!-- page 1 -->\n# Mạng\nDữ liệu được truyền trên bus."
    start = text.index("Dữ liệu")
    return {"format": "prepared-chunks-v1", "text": text,
            "source_hash": sha256(text.encode()).hexdigest(),
            "original_source_uri": "local://book.md",
            "preparation": {"numbered_text": "[1] Dữ liệu được truyền trên bus."},
            "prepared_chunks": [{"text": text[start:], "start_offset": start, "end_offset": len(text),
                "heading_path": ["Mạng"], "title": "Truyền dữ liệu", "summary": "Bus truyền dữ liệu.",
                "keywords": ["bus", "dữ liệu", "truyền thông"], "metadata": {"sentence_ids": [1], "pages": [1]}}]}


async def test_prepared_chunks_skip_chunking_and_embed_summary_keywords_with_existing_ingestion(tmp_path):
    document = NormalizedDocumentRequest.model_validate(prepared_payload())

    class NoRechunk:
        def chunk(self, document):
            raise AssertionError("Prepared chunks must never be chunked again")

    class CaptureEncoder(MockDenseEncoder):
        def __init__(self):
            super().__init__(dimension=4)
            self.inputs = []

        def encode(self, text):
            self.inputs.append(text)
            return super().encode(text)

    encoder, vectors, graph = CaptureEncoder(), FakeVectorWriter(), FakeGraphWriter()
    processor = IngestionJobProcessor(reader=FakeReader(document), dense_encoder=encoder,
        vector_writer=vectors, graph_writer=graph, chunking_router=NoRechunk(),
        operation_store=InMemoryIndexingOperationStore(), artifacts=IngestionArtifacts(tmp_path))
    result = await processor.process(_command())
    assert result.chunk_count == 1
    point = vectors.upserted[0][0]
    assert point.payload["source_text"] == document.prepared_chunks[0].text
    assert document.prepared_chunks[0].summary in point.payload["search_text"]
    assert all(word in point.payload["search_text"] for word in document.prepared_chunks[0].keywords)
    assert point.payload["summary"] == "Bus truyền dữ liệu."
    assert point.payload["keywords"] == ["bus", "dữ liệu", "truyền thông"]
    assert point.payload["search_text"] in encoder.inputs
    assert point.sparse_text == point.payload["search_text"]
    assert point.payload["source_uri"] == "local://book.md"
    assert len(graph.upserted[0].nodes) == 2


async def test_retry_uses_frozen_prepared_input_even_if_original_file_changes(tmp_path):
    original = NormalizedDocumentRequest.model_validate(prepared_payload())
    artifacts = IngestionArtifacts(tmp_path)
    artifacts.snapshot("ing-1", original.text)
    artifacts.input_document("ing-1", original.model_dump(mode="json"))
    reader = FakeReader(NormalizedDocumentRequest(text="Changed file"))
    vectors = FakeVectorWriter()
    await IngestionJobProcessor(reader=reader, dense_encoder=MockDenseEncoder(dimension=4),
        vector_writer=vectors, graph_writer=FakeGraphWriter(),
        operation_store=InMemoryIndexingOperationStore(), artifacts=artifacts).process(_command())
    assert vectors.upserted[0][0].payload["summary"] == original.prepared_chunks[0].summary
    assert vectors.upserted[0][0].payload["source_text"] == original.prepared_chunks[0].text


async def test_partial_prepared_snapshot_fails_closed_instead_of_rechunking(tmp_path):
    from dataclasses import replace

    artifacts = IngestionArtifacts(tmp_path)
    artifacts.snapshot("ing-1", prepared_payload()["text"])
    vectors = FakeVectorWriter()
    with pytest.raises(ValueError, match="prepared input"):
        await IngestionJobProcessor(reader=FakeReader(NormalizedDocumentRequest(text="changed")),
            dense_encoder=MockDenseEncoder(dimension=4), vector_writer=vectors,
            graph_writer=FakeGraphWriter(), operation_store=InMemoryIndexingOperationStore(),
            artifacts=artifacts).process(replace(_command(), source_uri="local://book.chunks.json"))
    assert not vectors.upserted


async def test_retry_repairs_missing_source_snapshot_from_full_prepared_input(tmp_path):
    original = NormalizedDocumentRequest.model_validate(prepared_payload())
    artifacts = IngestionArtifacts(tmp_path)
    artifacts.input_document("ing-1", original.model_dump(mode="json"))
    vectors = FakeVectorWriter()
    await IngestionJobProcessor(reader=FakeReader(NormalizedDocumentRequest(text="changed")),
        dense_encoder=MockDenseEncoder(dimension=4), vector_writer=vectors,
        graph_writer=FakeGraphWriter(), operation_store=InMemoryIndexingOperationStore(),
        artifacts=artifacts).process(_command())
    assert artifacts.snapshot("ing-1") == original.text
    assert vectors.upserted[0][0].payload["summary"] == original.prepared_chunks[0].summary


async def test_prepared_file_is_discoverable_and_preview_uses_source_not_raw_json(tmp_path):
    import json

    from packages.modules.ingestion.services.sources import MarkdownSources

    path = tmp_path / "book.chunks.json"
    path.write_text(json.dumps(prepared_payload(), ensure_ascii=False), encoding="utf-8")
    catalog = MarkdownSources(tmp_path)
    assert catalog.list()["sources"][0]["source_uri"] == "local://book.chunks.json"
    preview = await catalog.preview("local://book.chunks.json")
    assert preview["format"] == "prepared-chunks-v1"
    assert preview["chunk_count"] == 1
    assert preview["text"] == prepared_payload()["text"]


@pytest.mark.parametrize("change", [
    {"source_hash": "0" * 64},
    {"prepared_chunks": []},
    {"format": None},
])
def test_prepared_input_rejects_bad_checksum_empty_chunks_and_missing_format(change):
    with pytest.raises(ValueError):
        NormalizedDocumentRequest.model_validate({**prepared_payload(), **change})


def test_prepared_input_rejects_bad_offsets_and_missing_enrichment():
    for change in [{"end_offset": 10000}, {"summary": " "}, {"keywords": []}]:
        data = prepared_payload()
        data["prepared_chunks"][0].update(change)
        with pytest.raises(ValueError):
            NormalizedDocumentRequest.model_validate(data)
