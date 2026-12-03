import pytest

from packages.modules.ingestion.services.batch_dispatcher import IngestionBatchDispatcher
from tests.ingestion.fakes import InMemoryIndexingOperationStore


class FakeQueue:
    def __init__(self) -> None:
        self.enqueued: list[dict[str, object]] = []

    def enqueue(self, *, payload: dict[str, object], task_id: str) -> None:
        self.enqueued.append({"payload": payload, "task_id": task_id})


class FailingQueue:
    def enqueue(self, *, payload: dict[str, object], task_id: str) -> None:
        raise RuntimeError("broker unavailable")


def _dispatcher(
    queue: object | None = None, store: InMemoryIndexingOperationStore | None = None
) -> IngestionBatchDispatcher:
    return IngestionBatchDispatcher(
        task_queue=queue or FakeQueue(),
        operation_store=store or InMemoryIndexingOperationStore(),
    )


async def test_one_job_is_queued_per_source_uri_in_order():
    queue = FakeQueue()

    batch = await _dispatcher(queue).dispatch(
        batch_id="batch-1",
        tenant_id="tenant-a",
        kb_id="kb_test",
        source_uris=["local://bucket/a.json", "local://bucket/b.json", "local://bucket/c.json"],
    )

    assert [job.sequence for job in batch.jobs] == [0, 1, 2]
    assert [job.source_uri for job in batch.jobs] == [
        "local://bucket/a.json",
        "local://bucket/b.json",
        "local://bucket/c.json",
    ]
    assert [item["payload"]["source_uri"] for item in queue.enqueued] == [
        "local://bucket/a.json",
        "local://bucket/b.json",
        "local://bucket/c.json",
    ]


async def test_identifiers_are_unique_and_prefixed_for_correlation():
    batch = await _dispatcher().dispatch(
        batch_id="batch-1",
        tenant_id="tenant-a",
        kb_id="kb_test",
        source_uris=["local://bucket/a.json", "local://bucket/b.json"],
    )

    job_ids = [job.ingestion_job_id for job in batch.jobs]
    event_ids = [job.event_id for job in batch.jobs]
    assert all(job_id.startswith("ing-") for job_id in job_ids)
    assert all(event_id.startswith("evt-") for event_id in event_ids)
    assert len(set(job_ids)) == 2
    assert len(set(event_ids)) == 2


async def test_the_task_id_is_the_event_id_so_a_redelivery_is_deduplicated():
    queue = FakeQueue()

    batch = await _dispatcher(queue).dispatch(
        batch_id="batch-1",
        tenant_id="tenant-a",
        kb_id="kb_test",
        source_uris=["local://bucket/a.json"],
    )

    assert queue.enqueued[0]["task_id"] == batch.jobs[0].event_id


async def test_the_queued_payload_is_a_complete_job_command():
    queue = FakeQueue()

    batch = await _dispatcher(queue).dispatch(
        batch_id="batch-1",
        tenant_id="tenant-a",
        kb_id="kb_test",
        source_uris=["local://bucket/a.json"],
    )

    payload = queue.enqueued[0]["payload"]
    assert payload == {
        "event_id": batch.jobs[0].event_id,
        "batch_id": "batch-1",
        "tenant_id": "tenant-a",
        "kb_id": "kb_test",
        "ingestion_job_id": batch.jobs[0].ingestion_job_id,
        "source_uri": "local://bucket/a.json",
        "sequence": 0,
    }


async def test_every_operation_is_persisted_before_anything_is_enqueued():
    class CountingStore(InMemoryIndexingOperationStore):
        def __init__(self) -> None:
            super().__init__()
            self.created: list[str] = []

        async def create_or_resume(self, **kwargs: object):
            self.created.append(str(kwargs["operation_id"]))
            return await super().create_or_resume(**kwargs)

    store = CountingStore()

    with pytest.raises(RuntimeError):
        await _dispatcher(FailingQueue(), store).dispatch(
            batch_id="batch-1",
            tenant_id="tenant-a",
            kb_id="kb_test",
            source_uris=["local://bucket/a.json", "local://bucket/b.json"],
        )

    # Both checkpoints exist even though the broker rejected the first enqueue, so
    # the caller can observe the dispatch gap and retry it.
    assert len(store.created) == 2
    for operation_id in store.created:
        assert await store.get(operation_id=operation_id) is not None


async def test_the_batch_echoes_its_routing_decisions():
    batch = await _dispatcher().dispatch(
        batch_id="batch-1",
        tenant_id="tenant-a",
        kb_id="kb_test",
        source_uris=["local://bucket/a.json"],
    )

    assert batch.batch_id == "batch-1"
    assert batch.tenant_id == "tenant-a"
    assert batch.kb_id == "kb_test"


async def test_an_invalid_kb_id_is_refused_before_any_work():
    queue = FakeQueue()

    with pytest.raises(ValueError):
        await _dispatcher(queue).dispatch(
            batch_id="batch-1",
            tenant_id="tenant-a",
            kb_id="not a kb",
            source_uris=["local://bucket/a.json"],
        )

    assert queue.enqueued == []


async def test_an_empty_uri_list_queues_nothing():
    queue = FakeQueue()

    batch = await _dispatcher(queue).dispatch(
        batch_id="batch-1", tenant_id="tenant-a", kb_id="kb_test", source_uris=[]
    )

    assert batch.jobs == ()
    assert queue.enqueued == []


async def test_retry_requeues_a_compensated_terminal_failure():
    store = InMemoryIndexingOperationStore()
    queue = FakeQueue()
    dispatcher = _dispatcher(queue, store)
    batch = await dispatcher.dispatch(
        batch_id="batch-1",
        tenant_id="tenant-a",
        kb_id="kb_test",
        source_uris=["local://bucket/a.json"],
    )
    job_id = batch.jobs[0].ingestion_job_id
    await store.mark_failed(operation_id=job_id, error=RuntimeError("boom"), retryable=True)
    queue.enqueued.clear()

    job = await dispatcher.retry_failed(ingestion_job_id=job_id)

    assert job is not None
    assert job.ingestion_job_id == job_id
    assert job.source_uri == "local://bucket/a.json"
    assert job.sequence == 0
    assert queue.enqueued[0]["task_id"] == job.event_id


async def test_retry_is_refused_for_a_job_that_is_not_a_terminal_failure():
    store = InMemoryIndexingOperationStore()
    queue = FakeQueue()
    dispatcher = _dispatcher(queue, store)
    batch = await dispatcher.dispatch(
        batch_id="batch-1",
        tenant_id="tenant-a",
        kb_id="kb_test",
        source_uris=["local://bucket/a.json"],
    )
    queue.enqueued.clear()

    job = await dispatcher.retry_failed(ingestion_job_id=batch.jobs[0].ingestion_job_id)

    assert job is None
    assert queue.enqueued == []


async def test_retry_of_an_unknown_job_returns_nothing():
    assert await _dispatcher().retry_failed(ingestion_job_id="ing-missing") is None


async def test_a_stored_payload_without_a_usable_sequence_is_rejected():
    store = InMemoryIndexingOperationStore()
    await store.create_or_resume(
        operation_id="ing-1",
        kb_id="kb_test",
        source_uri="local://bucket/a.json",
        command_payload={"event_id": "evt-1", "sequence": "0"},
    )
    await store.mark_failed(operation_id="ing-1", error=RuntimeError("boom"), retryable=True)

    with pytest.raises(ValueError) as info:
        await _dispatcher(store=store).retry_failed(ingestion_job_id="ing-1")

    assert "invalid sequence" in str(info.value)


async def test_same_batch_and_source_in_different_kbs_have_distinct_durable_jobs():
    store = InMemoryIndexingOperationStore()
    dispatcher = _dispatcher(store=store)
    first = await dispatcher.dispatch(
        batch_id="shared-batch",
        tenant_id="tenant",
        kb_id="kb-one",
        source_uris=["local://bucket/document.json"],
    )
    second = await dispatcher.dispatch(
        batch_id="shared-batch",
        tenant_id="tenant",
        kb_id="kb-two",
        source_uris=["local://bucket/document.json"],
    )
    first_job, second_job = first.jobs[0], second.jobs[0]
    assert first_job.ingestion_job_id != second_job.ingestion_job_id
    assert first_job.event_id != second_job.event_id
    assert (await store.get(operation_id=first_job.ingestion_job_id)).kb_id == "kb-one"
    assert (await store.get(operation_id=second_job.ingestion_job_id)).kb_id == "kb-two"
