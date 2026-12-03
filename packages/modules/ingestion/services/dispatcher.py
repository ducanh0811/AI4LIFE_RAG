"""Queue one source file with durable progress before publishing its task."""

from dataclasses import dataclass
from uuid import uuid4

from packages.modules.ingestion.domain.sources import parse_local_uri
from packages.modules.ingestion.integrations.tasks import IngestionTaskQueue
from packages.modules.ingestion.services.indexing.operation_store import IndexingOperationStore


@dataclass(frozen=True)
class QueuedIngestionJob:
    ingestion_job_id: str
    source_uri: str


class IngestionDispatcher:
    def __init__(self, *, task_queue: IngestionTaskQueue, operation_store: IndexingOperationStore):
        self._task_queue = task_queue
        self._operation_store = operation_store

    async def dispatch(self, *, source_uri: str) -> QueuedIngestionJob:
        parse_local_uri(source_uri)
        job = QueuedIngestionJob(ingestion_job_id=str(uuid4()), source_uri=source_uri)
        payload = {"ingestion_job_id": job.ingestion_job_id, "source_uri": source_uri}
        await self._operation_store.create_or_resume(
            operation_id=job.ingestion_job_id, source_uri=source_uri, command_payload=payload
        )
        self._task_queue.enqueue(payload=payload, task_id=job.ingestion_job_id)
        return job

    async def resume_failed(self, *, ingestion_job_id: str) -> QueuedIngestionJob | None:
        operation = await self._operation_store.resume_failed(operation_id=ingestion_job_id)
        if operation is None:
            return None
        payload = dict(operation.command_payload)
        self._task_queue.enqueue(payload=payload, task_id=operation.operation_id)
        return QueuedIngestionJob(ingestion_job_id=operation.operation_id,
                                  source_uri=operation.source_uri)
