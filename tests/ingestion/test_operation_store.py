import pytest

from packages.modules.ingestion.domain.indexing_operations import (
    CompensationState,
    IndexingOperationState,
    IndexingStageState,
)
from tests.ingestion.fakes import InMemoryIndexingOperationStore

PAYLOAD = {
    "event_id": "evt-1",
    "batch_id": "batch-1",
    "kb_id": "kb_test",
    "ingestion_job_id": "ing-1",
    "source_uri": "local://bucket/a.json",
    "sequence": 0,
}


async def _seeded() -> InMemoryIndexingOperationStore:
    store = InMemoryIndexingOperationStore()
    await store.create_or_resume(
        operation_id="ing-1",
        kb_id="kb_test",
        source_uri="local://bucket/a.json",
        command_payload=PAYLOAD,
    )
    return store


async def test_create_or_resume_starts_pending_and_is_idempotent():
    store = InMemoryIndexingOperationStore()

    first = await store.create_or_resume(
        operation_id="ing-1", kb_id="kb_test", source_uri="local://b/a", command_payload=PAYLOAD
    )
    second = await store.create_or_resume(
        operation_id="ing-1", kb_id="other", source_uri="local://b/other", command_payload={}
    )

    assert first.state is IndexingOperationState.PENDING
    assert first.compensation_state is CompensationState.NOT_REQUIRED
    # Resuming must not overwrite the original command.
    assert second.kb_id == "kb_test"
    assert second.source_uri == "local://b/a"


async def test_unknown_operation_is_reported_as_missing():
    store = InMemoryIndexingOperationStore()

    assert await store.get(operation_id="nope") is None
    assert await store.claim_for_processing(operation_id="nope") is None
    assert await store.retry_failed(operation_id="nope") is None


async def test_claiming_moves_the_operation_to_processing():
    store = await _seeded()

    claimed = await store.claim_for_processing(operation_id="ing-1")

    assert claimed is not None
    assert claimed.state is IndexingOperationState.PROCESSING


async def test_a_completed_operation_cannot_be_claimed_again():
    store = await _seeded()
    await store.claim_for_processing(operation_id="ing-1")
    await store.mark_completed(operation_id="ing-1")

    assert await store.claim_for_processing(operation_id="ing-1") is None


async def test_record_document_pins_the_resolved_document():
    store = await _seeded()

    operation = await store.record_document(operation_id="ing-1", document_id="doc")

    assert operation.document_id == "doc"


async def test_record_document_is_idempotent_for_the_same_document():
    store = await _seeded()
    await store.record_document(operation_id="ing-1", document_id="doc")

    again = await store.record_document(operation_id="ing-1", document_id="doc")
    assert again.document_id == "doc"


async def test_record_document_refuses_a_different_document_for_the_same_job():
    store = await _seeded()
    await store.record_document(operation_id="ing-1", document_id="doc")

    with pytest.raises(ValueError) as info:
        await store.record_document(operation_id="ing-1", document_id="other-doc")

    assert "different document" in str(info.value)


async def test_each_stage_checkpoint_is_recorded_independently():
    store = await _seeded()

    for stage, attribute in (
        ("qdrant", "qdrant_state"),
        ("neo4j_projection", "neo4j_projection_state"),
    ):
        operation = await store.mark_stage(operation_id="ing-1", stage=stage)
        assert getattr(operation, attribute) is IndexingStageState.COMPLETED


async def test_an_unknown_stage_name_is_rejected():
    store = await _seeded()

    with pytest.raises(ValueError) as info:
        await store.mark_stage(operation_id="ing-1", stage="elasticsearch")

    assert "unsupported indexing operation stage" in str(info.value)


async def test_mark_failed_records_the_error_type_and_increments_the_attempt():
    store = await _seeded()

    await store.mark_failed(operation_id="ing-1", error=RuntimeError("boom"), retryable=True)

    operation = await store.get(operation_id="ing-1")
    assert operation is not None
    assert operation.state is IndexingOperationState.FAILED
    assert operation.last_error == "RuntimeError"
    assert operation.attempt_count == 1
    assert operation.retryable is True


async def test_a_retryable_failure_releases_the_operation_for_the_next_attempt():
    store = await _seeded()

    await store.record_retryable_failure(operation_id="ing-1", error=TimeoutError("slow"))

    operation = await store.get(operation_id="ing-1")
    assert operation is not None
    assert operation.state is IndexingOperationState.PENDING
    assert operation.attempt_count == 1
    assert operation.retryable is True


async def test_retry_failed_resets_every_stage_checkpoint():
    store = await _seeded()
    await store.mark_stage(operation_id="ing-1", stage="qdrant")
    await store.mark_stage(operation_id="ing-1", stage="neo4j_projection")
    await store.mark_failed(operation_id="ing-1", error=RuntimeError("boom"), retryable=True)

    operation = await store.retry_failed(operation_id="ing-1")

    assert operation is not None
    assert operation.state is IndexingOperationState.PENDING
    assert operation.qdrant_state is IndexingStageState.PENDING
    assert operation.last_error is None
    assert operation.compensation_state is CompensationState.NOT_REQUIRED


async def test_a_permanent_failure_is_not_retryable():
    store = await _seeded()
    await store.mark_failed(operation_id="ing-1", error=ValueError("bad"), retryable=False)

    assert await store.retry_failed(operation_id="ing-1") is None


async def test_retry_is_blocked_until_compensation_settles():
    store = await _seeded()
    await store.mark_failed(operation_id="ing-1", error=RuntimeError("boom"), retryable=True)
    await store.mark_compensation(operation_id="ing-1", state=CompensationState.PENDING)

    assert await store.retry_failed(operation_id="ing-1") is None

    await store.mark_compensation(operation_id="ing-1", state=CompensationState.COMPLETED)
    assert await store.retry_failed(operation_id="ing-1") is not None


async def test_a_still_processing_operation_cannot_be_retried():
    store = await _seeded()
    await store.claim_for_processing(operation_id="ing-1")

    assert await store.retry_failed(operation_id="ing-1") is None


async def test_mark_completed_clears_the_last_error():
    store = await _seeded()
    await store.record_retryable_failure(operation_id="ing-1", error=RuntimeError("boom"))

    operation = await store.mark_completed(operation_id="ing-1")

    assert operation.state is IndexingOperationState.COMPLETED
    assert operation.last_error is None
