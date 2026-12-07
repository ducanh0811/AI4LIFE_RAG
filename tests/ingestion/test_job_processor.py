import pytest

from packages.modules.ingestion.api.schemas import NormalizedDocumentRequest
from packages.modules.ingestion.domain.indexing_operations import IndexingStageState
from packages.modules.ingestion.services.indexing.job_processor import (
    IngestionJobCommand,
    IngestionJobProcessor,
    IngestionJobResult,
)
from tests.ingestion.fakes import InMemoryIndexingOperationStore, MockDenseEncoder

TEXT = """# Catalog quat cong nghiep

## Quat ly tam CF-200
Model CF-200 la quat ly tam dat luu luong 18.000-22.000 m3/h, cot ap tinh 850 Pa.
Phu hop he thong ong gio dai va loc bui cong nghiep. Do on 78 dB.

## Quat huong truc AF-100
Model AF-100 la quat huong truc luu luong 12.000 m3/h, cot ap thap 220 Pa.
Dung cho thong gio nha xuong va giai nhiet. Do on 65 dB.
"""

PAYLOAD = {
    "ingestion_job_id": "ing-1",
    "source_uri": "local://novodan-platform/normalized/doc.json",
}


def _document() -> NormalizedDocumentRequest:
    return NormalizedDocumentRequest(text=TEXT)


class FakeReader:
    def __init__(self, document: NormalizedDocumentRequest) -> None:
        self._document = document
        self.calls: list[str] = []

    async def read(self, source_uri: str) -> NormalizedDocumentRequest:
        self.calls.append(source_uri)
        return self._document


class FakeVectorWriter:
    def __init__(self) -> None:
        self.upserted: list[tuple] = []
        self.deleted: list[tuple[str, str, str | None]] = []

    def upsert(self, index_points: tuple) -> None:
        self.upserted.append(index_points)

    def delete_document(self, *, operation_id: str | None = None) -> None:
        self.deleted.append(operation_id)


class FakeGraphWriter:
    def __init__(self) -> None:
        self.upserted: list = []
        self.deleted: list[tuple[str, str, str, str | None]] = []

    def upsert(self, projection) -> None:
        self.upserted.append(projection)

    def delete_document(self, *, operation_id: str | None = None) -> None:
        self.deleted.append(operation_id)


def _processor(
    *,
    reader: FakeReader,
    vector_writer: FakeVectorWriter,
    graph_writer: FakeGraphWriter,
    operation_store: InMemoryIndexingOperationStore,
) -> IngestionJobProcessor:
    return IngestionJobProcessor(
        reader=reader,
        dense_encoder=MockDenseEncoder(dimension=4),
        vector_writer=vector_writer,
        graph_writer=graph_writer,
        operation_store=operation_store,
    )


def _command(**overrides: object) -> IngestionJobCommand:
    return IngestionJobCommand.from_payload({**PAYLOAD, **overrides})


async def test_text_ingestion_does_not_claim_pdf_extraction_ran():
    store = InMemoryIndexingOperationStore()
    await _processor(
        reader=FakeReader(_document().model_copy(update={"extraction": None})),
        vector_writer=FakeVectorWriter(),
        graph_writer=FakeGraphWriter(),
        operation_store=store,
    ).process(_command())
    operation = await store.get(operation_id="ing-1")
    assert "extract" not in [step.name for step in operation.steps]


# --------------------------------------------------------------------------- #
# command parsing
# --------------------------------------------------------------------------- #
def test_command_round_trips_through_its_payload():
    command = _command(attempt=2)

    assert command.as_payload() == {
        "ingestion_job_id": "ing-1",
        "source_uri": "local://novodan-platform/normalized/doc.json",
        "attempt": 2,
    }


def test_command_defaults_to_the_first_attempt():
    command = _command()
    assert command.attempt == 0


def test_command_processing_profile_survives_retry_payload():
    command = _command(processing_profile="industrial_networks_llm_v1")
    assert command.processing_profile == "industrial_networks_llm_v1"
    assert IngestionJobCommand.from_payload(command.as_payload()).processing_profile == command.processing_profile


async def test_book_preparation_failure_never_replaces_ready_index(tmp_path):
    from packages.modules.ingestion.core.config import Settings
    from packages.modules.ingestion.integrations.artifacts import IngestionArtifacts

    class FailedPreparation:
        async def prepare(self, document):
            raise ValueError("LLM semantic boundaries invalid")

    artifacts = IngestionArtifacts(tmp_path / "artifacts")
    artifacts.complete("previous", {"chunks": []})
    vector, graph = FakeVectorWriter(), FakeGraphWriter()
    processor = IngestionJobProcessor(
        reader=FakeReader(_document()), dense_encoder=MockDenseEncoder(dimension=4),
        vector_writer=vector, graph_writer=graph, operation_store=InMemoryIndexingOperationStore(),
        artifacts=artifacts, book_preparer=FailedPreparation(),
        settings=Settings(_env_file=None, data_dir=tmp_path),
    )
    with pytest.raises(ValueError, match="boundaries invalid"):
        await processor.process(_command(source_uri="local://Mang-truyen-thong-cong-nghiep.md"))
    assert vector.upserted == [] and graph.upserted == []
    assert artifacts.current()["ingestion_job_id"] == "previous"


async def test_default_profile_does_not_call_book_llm(tmp_path):
    from packages.modules.ingestion.core.config import Settings

    class UnexpectedPreparation:
        async def prepare(self, document):
            raise AssertionError("default profile must not call the LLM")

    vector, graph = FakeVectorWriter(), FakeGraphWriter()
    processor = IngestionJobProcessor(
        reader=FakeReader(_document()), dense_encoder=MockDenseEncoder(dimension=4),
        vector_writer=vector, graph_writer=graph, operation_store=InMemoryIndexingOperationStore(),
        book_preparer=UnexpectedPreparation(), settings=Settings(_env_file=None, data_dir=tmp_path),
    )
    result = await processor.process(_command(
        source_uri="local://Mang-truyen-thong-cong-nghiep.md", processing_profile="default",
    ))
    assert result.chunk_count > 0


async def test_book_preparation_metadata_is_written_to_immutable_job_artifacts(tmp_path):
    from hashlib import sha256

    from packages.modules.ingestion.core.config import Settings
    from packages.modules.ingestion.integrations.artifacts import IngestionArtifacts
    from packages.modules.ingestion.services.chunking.router import ChunkingRouter
    from packages.modules.ingestion.services.search_enrichment.contextual import (
        PreparedSearchDocuments,
    )
    from packages.modules.ingestion.services.search_enrichment.enricher import SearchEnricher

    seen = []

    class Prepared:
        async def prepare(self, document):
            seen.append(document)
            result = ChunkingRouter().chunk(document)
            return PreparedSearchDocuments(result, SearchEnricher().enrich(result.section_tree), {})

    artifacts = IngestionArtifacts(tmp_path / "artifacts")
    vector, graph = FakeVectorWriter(), FakeGraphWriter()
    processor = IngestionJobProcessor(
        reader=FakeReader(_document()), dense_encoder=MockDenseEncoder(dimension=4),
        vector_writer=vector, graph_writer=graph, operation_store=InMemoryIndexingOperationStore(),
        artifacts=artifacts, book_preparer=Prepared(), settings=Settings(_env_file=None, data_dir=tmp_path),
    )
    await processor.process(_command(source_uri="local://Mang-truyen-thong-cong-nghiep.md"))
    assert artifacts.snapshot("ing-1") == TEXT
    result = artifacts.result("ing-1")
    assert result["source_hash"] == sha256(TEXT.encode()).hexdigest()
    assert result["processing_profile"] == "industrial_networks_llm_v1"
    assert result["enrichment_enabled"] is True
    assert seen[0].metadata["source_hash"] == result["source_hash"]


@pytest.mark.parametrize("field", ["ingestion_job_id", "source_uri"])
def test_command_reports_missing_required_field(field):
    payload = dict(PAYLOAD)
    payload[field] = None
    with pytest.raises(ValueError, match="ingestion_job_id and source_uri"):
        IngestionJobCommand.from_payload(payload)


def test_command_rejects_a_boolean_attempt():
    with pytest.raises(ValueError):
        _command(attempt=True)


def test_command_rejects_a_negative_or_non_integer_attempt():
    for attempt in (-1, "1", 2.5):
        with pytest.raises(ValueError):
            IngestionJobCommand.from_payload({**PAYLOAD, "attempt": attempt})


def test_result_as_dict_announces_the_completion_event():
    result = IngestionJobResult(
        ingestion_job_id="ing-1",
        source_uri="local://bucket/a.json",
        chunk_count=2,
        qdrant_point_ids=("p1", "p2"),
        graph_node_count=5,
        graph_relationship_count=6,
    )

    payload = result.as_dict()

    assert payload["qdrant_point_ids"] == ["p1", "p2"]
    assert payload["chunk_count"] == 2
    assert not {"document_version_id", "version_sequence", "file_version_id"} & payload.keys()


# --------------------------------------------------------------------------- #
# processing
# --------------------------------------------------------------------------- #
async def test_a_new_job_writes_both_indexes_and_reports_consistent_counts():
    reader = FakeReader(_document())
    vector_writer = FakeVectorWriter()
    graph_writer = FakeGraphWriter()
    store = InMemoryIndexingOperationStore()

    result = await _processor(
        reader=reader,
        vector_writer=vector_writer,
        graph_writer=graph_writer,
        operation_store=store,
    ).process(_command())

    assert result is not None
    assert reader.calls == ["local://novodan-platform/normalized/doc.json"]
    assert result.chunk_count >= 1

    # Qdrant and Neo4j must describe the same chunk set.
    points = vector_writer.upserted[0]
    assert len(points) == result.chunk_count
    assert len(set(result.qdrant_point_ids)) == result.chunk_count
    projection = graph_writer.upserted[0]
    # tenant + kb + document nodes accompany one node per chunk.
    assert result.graph_node_count == result.chunk_count + 1
    assert len(projection.nodes) == result.graph_node_count
    assert result.graph_relationship_count == len(projection.relationships)


async def test_the_operation_is_completed_with_every_stage_checkpointed():
    store = InMemoryIndexingOperationStore()

    await _processor(
        reader=FakeReader(_document()),
        vector_writer=FakeVectorWriter(),
        graph_writer=FakeGraphWriter(),
        operation_store=store,
    ).process(_command())

    operation = await store.get(operation_id="ing-1")
    assert operation is not None
    assert operation.state.value == "completed"
    assert operation.qdrant_state is IndexingStageState.COMPLETED
    assert operation.neo4j_projection_state is IndexingStageState.COMPLETED


async def test_indexing_does_not_require_access_grants():
    result = await _processor(
        reader=FakeReader(_document()),
        vector_writer=FakeVectorWriter(),
        graph_writer=FakeGraphWriter(),
        operation_store=InMemoryIndexingOperationStore(),
    ).process(_command())
    assert result is not None


async def test_metadata_carries_the_source_and_job_provenance_into_the_index():
    vector_writer = FakeVectorWriter()

    await _processor(
        reader=FakeReader(_document()),
        vector_writer=vector_writer,
        graph_writer=FakeGraphWriter(),
        operation_store=InMemoryIndexingOperationStore(),
    ).process(_command())

    payload = vector_writer.upserted[0][0].payload
    assert payload["source_uri"] == "local://novodan-platform/normalized/doc.json"
    assert payload["ingestion_job_id"] == "ing-1"


async def test_a_job_that_cannot_be_claimed_is_skipped_without_writing():
    store = InMemoryIndexingOperationStore()
    await store.create_or_resume(
        operation_id="ing-1",
        source_uri=PAYLOAD["source_uri"],
        command_payload=PAYLOAD,
    )
    await store.claim_for_processing(operation_id="ing-1")
    await store.mark_completed(operation_id="ing-1")
    reader = FakeReader(_document())
    vector_writer = FakeVectorWriter()

    result = await _processor(
        reader=reader,
        vector_writer=vector_writer,
        graph_writer=FakeGraphWriter(),
        operation_store=store,
    ).process(_command())

    assert result is None
    assert reader.calls == []
    assert vector_writer.upserted == []


async def test_a_completed_qdrant_checkpoint_is_not_replayed_on_resume():
    store = InMemoryIndexingOperationStore()
    await store.create_or_resume(
        operation_id="ing-1",
        source_uri=PAYLOAD["source_uri"],
        command_payload=PAYLOAD,
    )
    await store.claim_for_processing(operation_id="ing-1")
    await store.mark_stage(operation_id="ing-1", stage="qdrant")
    vector_writer = FakeVectorWriter()
    graph_writer = FakeGraphWriter()

    result = await _processor(
        reader=FakeReader(_document()),
        vector_writer=vector_writer,
        graph_writer=graph_writer,
        operation_store=store,
    ).process(_command())

    assert result is not None
    assert vector_writer.upserted == []  # already durable from the previous attempt
    assert len(graph_writer.upserted) == 1


async def test_a_completed_projection_checkpoint_is_not_replayed_on_resume():
    store = InMemoryIndexingOperationStore()
    await store.create_or_resume(
        operation_id="ing-1",
        source_uri=PAYLOAD["source_uri"],
        command_payload=PAYLOAD,
    )
    await store.claim_for_processing(operation_id="ing-1")
    await store.mark_stage(operation_id="ing-1", stage="neo4j_projection")
    graph_writer = FakeGraphWriter()

    await _processor(
        reader=FakeReader(_document()),
        vector_writer=FakeVectorWriter(),
        graph_writer=graph_writer,
        operation_store=store,
    ).process(_command())

    assert graph_writer.upserted == []


async def test_success_does_not_run_compensation():
    vector_writer = FakeVectorWriter()
    graph_writer = FakeGraphWriter()

    await _processor(
        reader=FakeReader(_document()),
        vector_writer=vector_writer,
        graph_writer=graph_writer,
        operation_store=InMemoryIndexingOperationStore(),
    ).process(_command())

    assert vector_writer.deleted == []
    assert graph_writer.deleted == []


async def test_a_reader_failure_propagates_without_touching_either_index():
    class FailingReader:
        async def read(self, source_uri: str):
            raise RuntimeError("filesystem unavailable")

    vector_writer = FakeVectorWriter()
    graph_writer = FakeGraphWriter()

    with pytest.raises(RuntimeError):
        await _processor(
            reader=FailingReader(),
            vector_writer=vector_writer,
            graph_writer=graph_writer,
            operation_store=InMemoryIndexingOperationStore(),
        ).process(_command())

    assert vector_writer.upserted == []
    assert graph_writer.upserted == []


async def test_a_qdrant_failure_stops_before_the_graph_is_written():
    class FailingVectorWriter(FakeVectorWriter):
        def upsert(self, index_points: tuple) -> None:
            raise RuntimeError("qdrant unavailable")

    graph_writer = FakeGraphWriter()

    with pytest.raises(RuntimeError):
        await _processor(
            reader=FakeReader(_document()),
            vector_writer=FailingVectorWriter(),
            graph_writer=graph_writer,
            operation_store=InMemoryIndexingOperationStore(),
        ).process(_command())

    assert graph_writer.upserted == []


async def test_empty_chunk_output_still_replaces_previous_document_vectors():
    from packages.modules.ingestion.domain.chunking import ChunkingResult, SectionTree

    class EmptyChunker:
        def chunk(self, document):
            return ChunkingResult(
                section_tree=SectionTree(
                    document_id=document.document_id, strategy="empty", roots=[]
                ),
                chunks=(),
            )

    vector_writer, graph_writer = FakeVectorWriter(), FakeGraphWriter()
    processor = _processor(
        reader=FakeReader(_document()),
        vector_writer=vector_writer,
        graph_writer=graph_writer,
        operation_store=InMemoryIndexingOperationStore(),
    )
    processor._chunking_router = EmptyChunker()
    result = await processor.process(_command())
    assert result.chunk_count == 0
    assert vector_writer.upserted == []
    assert vector_writer.deleted == [None]
    assert {node.label for node in graph_writer.upserted[0].nodes} == {"Document"}
