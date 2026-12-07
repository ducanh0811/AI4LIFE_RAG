"""Celery tasks that execute normalized-document indexing."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import httpx
from celery import Task

from packages.config import Settings as ApplicationSettings
from packages.llm_json import JsonLLMClient
from packages.logging import get_logger
from packages.modules.ingestion.core.celery_app import celery_app
from packages.modules.ingestion.core.config import get_settings
from packages.modules.ingestion.domain.indexing_operations import (
    CompensationState,
    IndexingOperation,
    IndexingOperationState,
    IndexingStageState,
)
from packages.modules.ingestion.integrations.artifacts import IngestionArtifacts
from packages.modules.ingestion.integrations.neo4j import Neo4jGraphAdapter
from packages.modules.ingestion.integrations.qdrant import QdrantVectorAdapter
from packages.modules.ingestion.integrations.redis_operations import RedisIndexingOperationStore
from packages.modules.ingestion.integrations.storage import (
    LocalNormalizedDocumentReader,
    PermanentIngestionSourceError,
)
from packages.modules.ingestion.services.chunking.router import ChunkingRouter
from packages.modules.ingestion.services.chunking.token_counter import QwenTokenizerCounter
from packages.modules.ingestion.services.encoding.dense import ModelDenseEncoder
from packages.modules.ingestion.services.indexing.bundle_builder import IndexingBundleBuilder
from packages.modules.ingestion.services.indexing.embedding_batcher import IndexingEmbeddingBatcher
from packages.modules.ingestion.services.indexing.job_processor import (
    IngestionJobCommand,
    IngestionJobProcessor,
)
from packages.modules.ingestion.services.semantic_preparation import BookPreparation

logger = get_logger(__name__)


@dataclass(frozen=True)
class _TaskLifecycleOutcome:
    """The async lifecycle decision consumed by the synchronous Celery task."""

    result: dict[str, object] | None = None
    error: Exception | None = None
    operation: IndexingOperation | None = None
    should_retry: bool = False


def _build_processor(
    *, operation_store: RedisIndexingOperationStore
) -> tuple[
    IngestionJobProcessor,
    ModelDenseEncoder,
    Neo4jGraphAdapter,
    QdrantVectorAdapter,
]:
    settings = get_settings()
    vector_writer = QdrantVectorAdapter.from_settings(settings)
    graph_writer = Neo4jGraphAdapter.from_settings(settings)
    dense_encoder = ModelDenseEncoder.from_settings(settings)
    token_counter = QwenTokenizerCounter.from_settings(settings)
    chunking_router = ChunkingRouter(
        token_counter=token_counter,
        dense_encoder=dense_encoder,
    )
    embedding_batcher = IndexingEmbeddingBatcher.from_settings(
        token_counter=token_counter,
        settings=settings,
    )
    return (
        IngestionJobProcessor(
            reader=LocalNormalizedDocumentReader.from_settings(settings),
            dense_encoder=dense_encoder,
            vector_writer=vector_writer,
            graph_writer=graph_writer,
            chunking_router=chunking_router,
            bundle_builder=IndexingBundleBuilder(embedding_batcher=embedding_batcher),
            operation_store=operation_store,
            artifacts=IngestionArtifacts(settings.artifacts_dir),
            settings=settings,
            book_preparer=BookPreparation(
                settings=settings,
                client=JsonLLMClient(settings.json_llm_config(ApplicationSettings())),
                artifacts=IngestionArtifacts(settings.artifacts_dir),
                token_counter=token_counter,
            ),
        ),
        dense_encoder,
        graph_writer,
        vector_writer,
    )


@celery_app.task(name="ingestion.process_normalized_document", bind=True)
def process_normalized_document(self: Task, *, payload: dict[str, object]) -> dict[str, object]:
    """Run one idempotent indexing job and retry transient infrastructure failures."""
    settings = get_settings()
    command = IngestionJobCommand.from_payload(payload)
    outcome = asyncio.run(
        _run_task_lifecycle(
            command=command,
            retry_count=self.request.retries,
            max_retries=settings.celery_max_retries,
        )
    )
    if outcome.should_retry:
        assert outcome.error is not None
        raise self.retry(
            exc=outcome.error,
            countdown=settings.celery_retry_backoff_seconds,
            max_retries=settings.celery_max_retries,
        ) from outcome.error
    if outcome.error is not None:
        raise outcome.error
    assert outcome.result is not None
    return outcome.result


async def _run_task_lifecycle(
    *,
    command: IngestionJobCommand,
    retry_count: int,
    max_retries: int,
) -> _TaskLifecycleOutcome:
    """Keep every async adapter operation for one Celery task on one event loop."""
    settings = get_settings()
    dense_encoder: ModelDenseEncoder | None = None
    processor: IngestionJobProcessor | None = None
    graph_writer: Neo4jGraphAdapter | None = None
    vector_writer: QdrantVectorAdapter | None = None
    operation_store = RedisIndexingOperationStore.from_settings(settings)
    try:
        (
            processor,
            dense_encoder,
            graph_writer,
            vector_writer,
        ) = _build_processor(
            operation_store=operation_store,
        )
        result = await processor.process(command)
        if result is None:
            return _TaskLifecycleOutcome(
                result={
                    "event_type": "document.ingest.skipped",
                    "ingestion_job_id": command.ingestion_job_id,
                    "reason": "operation_not_claimed",
                }
            )
        return _TaskLifecycleOutcome(result=result.as_dict())
    except Exception as exc:
        retryable = _is_retryable_error(exc)
        if retryable and retry_count < max_retries:
            await _record_retryable_failure(operation_store, command, exc)
            return _TaskLifecycleOutcome(error=exc, should_retry=True)
        operation = await _finalize_terminal_failure(
            operation_store=operation_store,
            command=command,
            error=exc,
            vector_writer=vector_writer,
            graph_writer=graph_writer,
            retryable=retryable,
        )
        return _TaskLifecycleOutcome(error=exc, operation=operation)
    finally:
        if processor is not None and getattr(processor, "close", None) is not None:
            try:
                await processor.close()
            except Exception as close_error:
                logger.warning("ingestion.semantic_client_close.failed", error_type=type(close_error).__name__)
        _close_adapter(dense_encoder, "dense_encoder")
        _close_adapter(graph_writer, "graph_writer")
        await _close_operation_store(operation_store, command.ingestion_job_id)


def _close_adapter(
    adapter: ModelDenseEncoder | Neo4jGraphAdapter | None, adapter_name: str
) -> None:
    if adapter is None:
        return
    try:
        adapter.close()
    except Exception as close_error:
        logger.warning(
            "ingestion.adapter_close.failed",
            adapter=adapter_name,
            error_type=type(close_error).__name__,
        )


async def _close_operation_store(
    operation_store: RedisIndexingOperationStore, ingestion_job_id: str
) -> None:
    try:
        await operation_store.close()
    except Exception as close_error:
        logger.warning(
            "ingestion.operation_store_close.failed",
            ingestion_job_id=ingestion_job_id,
            error_type=type(close_error).__name__,
        )


async def _record_retryable_failure(
    operation_store: RedisIndexingOperationStore,
    command: IngestionJobCommand,
    error: Exception,
) -> None:
    try:
        await operation_store.record_retryable_failure(
            operation_id=command.ingestion_job_id,
            error=error,
        )
    except Exception as record_error:
        logger.exception(
            "ingestion.retry_state_recording.failed",
            ingestion_job_id=command.ingestion_job_id,
            error_type=type(record_error).__name__,
        )


async def _finalize_terminal_failure(
    *,
    operation_store: RedisIndexingOperationStore,
    command: IngestionJobCommand,
    error: Exception,
    vector_writer: QdrantVectorAdapter | None,
    graph_writer: Neo4jGraphAdapter | None,
    retryable: bool,
) -> IndexingOperation | None:
    operation = await operation_store.get(operation_id=command.ingestion_job_id)
    if operation is None:
        logger.error(
            "ingestion.terminal_failure.operation_missing",
            ingestion_job_id=command.ingestion_job_id,
        )
        return None

    # A write may have committed before its Redis response was lost. Completed
    # tombstones deliberately omit stage checkpoints; never roll those writes back.
    if operation.state == IndexingOperationState.COMPLETED:
        return operation

    try:
        writes_completed = (
            operation.qdrant_state == IndexingStageState.COMPLETED
            and operation.neo4j_projection_state == IndexingStageState.COMPLETED
        )
        write_may_have_started = (
            getattr(error, "ingestion_stage", "") in {"qdrant.upsert", "neo4j.upsert"}
            or operation.qdrant_state == IndexingStageState.COMPLETED
            or operation.neo4j_projection_state == IndexingStageState.COMPLETED
        )
        if write_may_have_started and not writes_completed:
            operation = await operation_store.mark_compensation(
                operation_id=operation.operation_id,
                state=CompensationState.PENDING,
            )
            if vector_writer is None or graph_writer is None:
                raise RuntimeError("cannot compensate without Qdrant and Neo4j adapters")
            vector_writer.delete_document(
                operation_id=operation.operation_id,
            )
            graph_writer.delete_document(
                operation_id=operation.operation_id,
            )
            operation = await operation_store.mark_compensation(
                operation_id=operation.operation_id,
                state=CompensationState.COMPLETED,
            )
        else:
            operation = await operation_store.mark_compensation(
                operation_id=operation.operation_id,
                state=CompensationState.NOT_REQUIRED,
            )
    except Exception as compensation_error:
        logger.exception(
            "ingestion.compensation.failed",
            ingestion_job_id=command.ingestion_job_id,
            error_type=type(compensation_error).__name__,
        )
        operation = await operation_store.mark_compensation(
            operation_id=operation.operation_id,
            state=CompensationState.FAILED,
        )

    await operation_store.mark_failed(
        operation_id=operation.operation_id,
        error=error,
        retryable=retryable,
    )
    return await operation_store.get(operation_id=operation.operation_id)


def _is_retryable_error(error: Exception) -> bool:
    if isinstance(error, (PermanentIngestionSourceError, ValueError)):
        return False
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code >= 500
    if isinstance(error, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    return True
