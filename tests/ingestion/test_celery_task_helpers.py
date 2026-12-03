import httpx

from packages.modules.ingestion.domain.indexing_operations import (
    CompensationState,
    IndexingOperationState,
)
from packages.modules.ingestion.integrations.storage import (
    PermanentIngestionSourceError,
    RetryableIngestionSourceError,
)
from packages.modules.ingestion.services.celery_tasks import (
    _finalize_terminal_failure,
    _is_retryable_error,
)
from packages.modules.ingestion.services.indexing.embedding_batcher import (
    EmbeddingInputTooLargeError,
)
from packages.modules.ingestion.services.indexing.job_processor import IngestionJobCommand
from tests.ingestion.fakes import InMemoryIndexingOperationStore

PAYLOAD = {
    "event_id": "evt-1",
    "batch_id": "batch-1",
    "tenant_id": "t_test",
    "kb_id": "kb_test",
    "ingestion_job_id": "ing-1",
    "source_uri": "local://bucket/a.json",
    "sequence": 0,
}


def _command() -> IngestionJobCommand:
    return IngestionJobCommand.from_payload(PAYLOAD)


def _http_status_error(status_code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://embedding/v1/embeddings")
    response = httpx.Response(status_code, request=request)
    return httpx.HTTPStatusError("boom", request=request, response=response)


class FakeVectorWriter:
    def __init__(self) -> None:
        self.deleted = []

    def delete_document(self, *, kb_id, document_id, operation_id=None):
        self.deleted.append((kb_id, document_id, operation_id))


class FakeGraphWriter:
    def __init__(self) -> None:
        self.deleted = []

    def delete_document(self, *, tenant_id, kb_id, document_id, operation_id=None):
        self.deleted.append((tenant_id, kb_id, document_id, operation_id))


async def _store_with_document(document: bool = True) -> InMemoryIndexingOperationStore:
    store = InMemoryIndexingOperationStore()
    await store.create_or_resume(
        operation_id="ing-1",
        kb_id="kb_test",
        source_uri="local://bucket/a.json",
        command_payload=PAYLOAD,
    )
    await store.claim_for_processing(operation_id="ing-1")
    if document:
        await store.record_document(
            operation_id="ing-1",
            document_id="doc-1",
        )
    return store


# --------------------------------------------------------------------------- #
# retry classification
# --------------------------------------------------------------------------- #
def test_a_permanent_source_error_is_never_retried():
    assert _is_retryable_error(PermanentIngestionSourceError("missing object")) is False


def test_every_value_error_is_treated_as_a_permanent_contract_breach():
    assert _is_retryable_error(ValueError("bad payload")) is False
    assert _is_retryable_error(EmbeddingInputTooLargeError("too long")) is False


def test_a_server_side_http_failure_is_retried_but_a_client_side_one_is_not():
    assert _is_retryable_error(_http_status_error(503)) is True
    assert _is_retryable_error(_http_status_error(500)) is True
    assert _is_retryable_error(_http_status_error(400)) is False
    assert _is_retryable_error(_http_status_error(422)) is False


def test_transport_failures_are_retried():
    assert _is_retryable_error(httpx.ConnectTimeout("slow")) is True
    assert _is_retryable_error(httpx.ConnectError("refused")) is True
    assert _is_retryable_error(RetryableIngestionSourceError("filesystem flaky")) is True


def test_an_unclassified_error_is_retried_by_default():
    assert _is_retryable_error(RuntimeError("unknown")) is True


# --------------------------------------------------------------------------- #
# terminal failure compensation
# --------------------------------------------------------------------------- #
async def test_a_failure_before_any_document_resolved_needs_no_compensation():
    store = await _store_with_document(document=False)
    vector_writer = FakeVectorWriter()

    operation = await _finalize_terminal_failure(
        operation_store=store,
        command=_command(),
        error=PermanentIngestionSourceError("missing object"),
        vector_writer=vector_writer,
        graph_writer=FakeGraphWriter(),
        retryable=False,
    )

    assert operation is not None
    assert operation.state is IndexingOperationState.FAILED
    assert operation.compensation_state is CompensationState.NOT_REQUIRED
    assert operation.retryable is False
    assert vector_writer.deleted == []


async def test_compensation_without_adapters_is_recorded_as_failed():
    store = await _store_with_document()

    operation = await _finalize_terminal_failure(
        operation_store=store,
        command=_command(),
        error=RuntimeError("boom"),
        vector_writer=None,
        graph_writer=None,
        retryable=True,
    )

    assert operation is not None
    assert operation.compensation_state is CompensationState.FAILED
    assert operation.state is IndexingOperationState.FAILED


async def test_a_missing_operation_cannot_be_finalized():
    operation = await _finalize_terminal_failure(
        operation_store=InMemoryIndexingOperationStore(),
        command=_command(),
        error=RuntimeError("boom"),
        vector_writer=FakeVectorWriter(),
        graph_writer=FakeGraphWriter(),
        retryable=True,
    )

    assert operation is None


async def test_terminal_failure_removes_only_the_current_jobs_writes():
    store = await _store_with_document()
    vector_writer, graph_writer = FakeVectorWriter(), FakeGraphWriter()
    operation = await _finalize_terminal_failure(
        operation_store=store,
        command=_command(),
        error=RuntimeError("projection failed"),
        vector_writer=vector_writer,
        graph_writer=graph_writer,
        retryable=True,
    )
    assert operation.compensation_state is CompensationState.COMPLETED
    assert vector_writer.deleted == [("kb_test", "doc-1", "ing-1")]
    assert graph_writer.deleted == [("t_test", "kb_test", "doc-1", "ing-1")]


async def test_failure_after_both_indexes_are_checkpointed_preserves_indexed_document():
    store = await _store_with_document()
    await store.mark_stage(operation_id="ing-1", stage="qdrant")
    await store.mark_stage(operation_id="ing-1", stage="neo4j_projection")
    vector_writer, graph_writer = FakeVectorWriter(), FakeGraphWriter()
    operation = await _finalize_terminal_failure(
        operation_store=store,
        command=_command(),
        error=RuntimeError("completion event failed"),
        vector_writer=vector_writer,
        graph_writer=graph_writer,
        retryable=True,
    )
    assert operation.compensation_state is CompensationState.NOT_REQUIRED
    assert vector_writer.deleted == []
    assert graph_writer.deleted == []


async def test_completed_operation_tombstone_cannot_be_compensated_or_marked_failed():
    store = await _store_with_document()
    # Completed Redis records may omit indexing stage flags after payload compaction.
    await store.mark_completed(operation_id="ing-1")
    vector_writer, graph_writer = FakeVectorWriter(), FakeGraphWriter()
    operation = await _finalize_terminal_failure(
        operation_store=store,
        command=_command(),
        error=RuntimeError("lost completion response"),
        vector_writer=vector_writer,
        graph_writer=graph_writer,
        retryable=True,
    )
    assert operation.state is IndexingOperationState.COMPLETED
    assert operation.compensation_state is CompensationState.NOT_REQUIRED
    assert vector_writer.deleted == []
    assert graph_writer.deleted == []
