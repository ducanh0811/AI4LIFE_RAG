import pytest


def test_artifacts_keep_snapshot_and_availability_across_restarts(tmp_path):
    from packages.modules.ingestion.integrations.artifacts import IngestionArtifacts

    store = IngestionArtifacts(tmp_path)
    assert store.snapshot("job-1", "A😀B") == "A😀B"
    assert store.snapshot("job-1", "edited") == "A😀B"
    store.begin("job-1")
    with pytest.raises(RuntimeError, match="unavailable"):
        store.require_ready()
    store.complete("job-1", {"source_uri": "local://book.md", "chunks": [], "text": "A😀B"})
    reopened = IngestionArtifacts(tmp_path)
    assert reopened.current()["ingestion_job_id"] == "job-1"
    assert reopened.result("job-1")["text"] == "A😀B"
    reopened.require_ready()
    with pytest.raises(RuntimeError, match="changed"):
        reopened.require_ready(expected_job=None)
    reopened.begin("job-2")
    with pytest.raises(RuntimeError, match="unavailable"):
        reopened.require_ready()


def test_artifact_paths_cannot_escape_and_lock_is_exclusive(tmp_path):
    from packages.modules.ingestion.integrations.artifacts import IngestionArtifacts

    store = IngestionArtifacts(tmp_path)
    with pytest.raises(ValueError):
        store.result("../escape")
    with store.lock():
        with pytest.raises(RuntimeError, match="Another ingestion"):
            with store.lock():
                pass


async def test_pipeline_retry_keeps_source_and_reuses_checkpoint(tmp_path):
    from packages.modules.ingestion.integrations.artifacts import IngestionArtifacts
    from tests.ingestion.fakes import InMemoryIndexingOperationStore
    from tests.ingestion.test_job_processor import (
        FakeGraphWriter,
        FakeReader,
        FakeVectorWriter,
        _command,
        _document,
        _processor,
    )

    class FlakyGraph(FakeGraphWriter):
        def upsert(self, projection):
            if not hasattr(self, "failed_once"):
                self.failed_once = True
                raise RuntimeError("temporary graph failure")
            super().upsert(projection)

    reader, vectors, graph = FakeReader(_document()), FakeVectorWriter(), FlakyGraph()
    store = InMemoryIndexingOperationStore()
    artifacts = IngestionArtifacts(tmp_path)
    processor = _processor(
        reader=reader, vector_writer=vectors, graph_writer=graph, operation_store=store
    )
    processor._artifacts = artifacts
    with pytest.raises(RuntimeError, match="temporary graph"):
        await processor.process(_command())
    with pytest.raises(RuntimeError, match="unavailable"):
        artifacts.require_ready()
    original = reader._document.text
    reader._document = type(reader._document)(text="changed source")
    await processor.process(_command())
    result = artifacts.result("ing-1")
    assert result["text"] == original
    assert len(vectors.upserted) == 1
    assert len(graph.upserted) == 1
    assert artifacts.current()["state"] == "ready"


def test_synthetic_chunk_body_is_separate_from_original_source_span():
    from packages.modules.ingestion.domain.chunking import SectionNode, SectionTree, TextChunk
    from packages.modules.ingestion.services.search_enrichment.enricher import SearchEnricher

    original = "| actual row |"
    chunk = TextChunk(
        id="a",
        ordinal=0,
        text="| repeated header |\n| actual row |",
        start_offset=0,
        end_offset=14,
        heading_path=(),
        strategy="markdown-table-v1",
        metadata={},
        content_type="table",
    )
    tree = SectionTree(
        strategy="test",
        roots=[
            SectionNode(
                id="s", title=None, level=0, heading_path=(), parent_id=None, content_chunks=[chunk]
            )
        ],
    )
    result = SearchEnricher().enrich(tree, source_snapshot=original)[0]
    assert result.source_text == "| repeated header |\n| actual row |"
    assert result.metadata["source_span_text"] == "| actual row |"


def test_inspection_survives_job_ttl_and_paginates_in_source_order(tmp_path):
    from fastapi.testclient import TestClient

    from packages.main import create_app
    from packages.modules.ingestion.core.config import Settings
    from packages.modules.ingestion.integrations.artifacts import IngestionArtifacts

    artifacts = IngestionArtifacts(tmp_path)
    artifacts.snapshot("job-1", "First\nSecond")
    artifacts.complete(
        "job-1",
        {
            "text": "First\nSecond",
            "source_uri": "local://book.md",
            "chunks": [
                {"point_id": "p2", "chunk_id": "b", "ordinal": 1, "source_text": "Second"},
                {"point_id": "p1", "chunk_id": "a", "ordinal": 0, "source_text": "First"},
            ],
        },
    )
    app = create_app()
    app.state.container._settings = Settings(artifacts_dir=tmp_path)
    client = TestClient(app)
    assert client.get("/v1/documents/current").json()["state"] == "ready"
    assert client.get("/v1/documents/ingestion-jobs/job-1/source").json()["text"] == "First\nSecond"
    first = client.get("/v1/documents/ingestion-jobs/job-1/chunks?limit=1").json()
    assert first["chunks"][0]["chunk_id"] == "a"
    assert first["next_offset"] == "1"
    last = client.get("/v1/documents/ingestion-jobs/job-1/chunks?limit=1&offset=1").json()
    assert last["chunks"][0]["chunk_id"] == "b"
    assert last["next_offset"] is None


async def test_lost_completion_response_recovers_from_durable_store(tmp_path):
    from packages.modules.ingestion.integrations.artifacts import IngestionArtifacts
    from tests.ingestion.fakes import InMemoryIndexingOperationStore
    from tests.ingestion.test_job_processor import (
        FakeGraphWriter,
        FakeReader,
        FakeVectorWriter,
        _command,
        _document,
        _processor,
    )

    class LostReply(InMemoryIndexingOperationStore):
        async def mark_completed(self, **kwargs):
            await super().mark_completed(**kwargs)
            raise RuntimeError("Redis reply lost")

    artifacts = IngestionArtifacts(tmp_path)
    processor = _processor(
        reader=FakeReader(_document()),
        vector_writer=FakeVectorWriter(),
        graph_writer=FakeGraphWriter(),
        operation_store=LostReply(),
    )
    processor._artifacts = artifacts
    result = await processor.process(_command())
    assert result.chunk_count > 0
    assert artifacts.current()["state"] == "ready"


async def test_chunking_can_be_inspected_before_embedding_finishes(tmp_path):
    from packages.modules.ingestion.integrations.artifacts import IngestionArtifacts
    from tests.ingestion.test_job_processor import (
        FakeReader,
        FakeVectorWriter,
        FakeGraphWriter,
        _document,
        _processor,
        _command,
    )
    from tests.ingestion.fakes import InMemoryIndexingOperationStore

    class UnavailableEncoder:
        def encode_many(self, texts):
            raise RuntimeError("Embedding still unavailable")

    artifacts = IngestionArtifacts(tmp_path)
    processor = _processor(
        reader=FakeReader(_document()),
        vector_writer=FakeVectorWriter(),
        graph_writer=FakeGraphWriter(),
        operation_store=InMemoryIndexingOperationStore(),
    )
    processor._artifacts = artifacts
    processor._dense_encoder = UnavailableEncoder()
    with pytest.raises(RuntimeError, match="Embedding"):
        await processor.process(_command())
    result = artifacts.result("ing-1")
    assert result["phase"] == "chunked"
    assert result["chunk_count"] > 0
    assert result["chunks"][0]["chunking_strategy"]
    assert artifacts.current() is None
