"""Queue URI jobs with durable checkpoints before dispatching to Celery."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import NAMESPACE_URL, uuid5

from packages.logging import get_logger
from packages.modules.ingestion.core.ingestion_logging import (
    IngestionLogContext,
    IngestionStageLogger,
)
from packages.modules.ingestion.domain.knowledge_bases import validate_kb_id, validate_tenant_id
from packages.modules.ingestion.integrations.tasks import IngestionTaskQueue
from packages.modules.ingestion.services.indexing.operation_store import (
    IndexingOperationStore,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class QueuedIngestionJob:
    ingestion_job_id: str
    event_id: str
    source_uri: str
    sequence: int


@dataclass(frozen=True)
class QueuedIngestionBatch:
    batch_id: str
    tenant_id: str
    kb_id: str
    jobs: tuple[QueuedIngestionJob, ...]


class IngestionBatchDispatcher:
    """Queue one ordered Celery task per object URI.

    The sequential loop is deliberate for MVP. Later, this class is the single
    seam for batch quotas, per-tenant concurrency, delayed dispatch, and
    priority scheduling without changing the HTTP contract.
    """

    name = "celery-dispatch-v1"

    def __init__(
        self,
        *,
        task_queue: IngestionTaskQueue,
        operation_store: IndexingOperationStore,
    ) -> None:
        self._task_queue = task_queue
        self._operation_store = operation_store
        self._stage_logger = IngestionStageLogger(logger)

    async def dispatch(
        self,
        *,
        batch_id: str,
        tenant_id: str,
        kb_id: str,
        source_uris: list[str],
    ) -> QueuedIngestionBatch:
        tenant_id = validate_tenant_id(tenant_id)
        kb_id = validate_kb_id(kb_id)
        batch_context = IngestionLogContext(batch_id=batch_id, kb_id=kb_id)
        self._stage_logger.event(
            "ingestion.accepted",
            batch_context,
            source_uri_count=len(source_uris),
            dispatch_strategy=self.name,
        )
        jobs = tuple(
            QueuedIngestionJob(
                ingestion_job_id=self._stable_id("ing", tenant_id, kb_id, batch_id, source_uri),
                event_id=self._stable_id("evt", tenant_id, kb_id, batch_id, source_uri),
                source_uri=source_uri,
                sequence=sequence,
            )
            for sequence, source_uri in enumerate(source_uris)
        )
        payloads = tuple(
            {
                "event_id": job.event_id,
                "batch_id": batch_id,
                "tenant_id": tenant_id,
                "kb_id": kb_id,
                "ingestion_job_id": job.ingestion_job_id,
                "source_uri": job.source_uri,
                "sequence": job.sequence,
            }
            for job in jobs
        )
        for job, payload in zip(jobs, payloads, strict=True):
            # Persist before enqueueing so callers can observe and retry a
            # dispatch gap; this service intentionally has no scheduler sweep.
            await self._operation_store.create_or_resume(
                operation_id=job.ingestion_job_id,
                kb_id=kb_id,
                source_uri=job.source_uri,
                command_payload=payload,
            )
        for job, payload in zip(jobs, payloads, strict=True):
            self._task_queue.enqueue(payload=payload, task_id=job.event_id)
            self._stage_logger.event(
                "ingestion.queued",
                IngestionLogContext.from_event(payload),
                task_id=job.event_id,
            )
        batch = QueuedIngestionBatch(
            batch_id=batch_id,
            tenant_id=tenant_id,
            kb_id=kb_id,
            jobs=jobs,
        )
        return batch

    @staticmethod
    def _stable_id(prefix: str, *parts: str) -> str:
        return f"{prefix}-{uuid5(NAMESPACE_URL, ':'.join(parts))}"

    async def retry_failed(self, *, ingestion_job_id: str) -> QueuedIngestionJob | None:
        """Explicitly requeue a compensated terminal failure (full replay)."""
        operation = await self._operation_store.retry_failed(operation_id=ingestion_job_id)
        return self._requeue(operation, event="ingestion.retry_queued")

    async def resume_failed(self, *, ingestion_job_id: str) -> QueuedIngestionJob | None:
        """Requeue a failed job so it resumes at the step where it died.

        Delegates the stage-state decision to the operation store (completed write
        stages are preserved unless compensation rolled them back), then re-enqueues
        the original command so the Celery task continues from the failed step.
        """
        operation = await self._operation_store.resume_failed(operation_id=ingestion_job_id)
        return self._requeue(operation, event="ingestion.resume_queued")

    def _requeue(self, operation: object, *, event: str) -> QueuedIngestionJob | None:
        if operation is None:
            return None
        payload = dict(operation.command_payload)
        sequence = payload.get("sequence")
        if not isinstance(sequence, int):
            raise ValueError("stored ingestion operation has an invalid sequence")
        job = QueuedIngestionJob(
            ingestion_job_id=operation.operation_id,
            event_id=str(payload["event_id"]),
            source_uri=operation.source_uri,
            sequence=sequence,
        )
        self._task_queue.enqueue(payload=payload, task_id=job.event_id)
        self._stage_logger.event(
            event,
            IngestionLogContext.from_event(payload),
            task_id=job.event_id,
        )
        return job
