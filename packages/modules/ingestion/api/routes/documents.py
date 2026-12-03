"""Asynchronous normalized-document indexing endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from packages.modules.ingestion.api.schemas import (
    DocumentChunksResponse,
    DocumentGraphResponse,
    IndexingOperationStatusResponse,
    IngestionBatchAcceptedResponse,
    IngestionBatchRequest,
    IngestionJobAcceptedResponse,
    IngestionJobRetryAcceptedResponse,
)
from packages.modules.ingestion.core.errors import ValidationError
from packages.modules.ingestion.deps import get_ingestion_batch_dispatcher, get_ingestion_inspector
from packages.modules.ingestion.services.batch_dispatcher import IngestionBatchDispatcher
from packages.modules.ingestion.services.inspection import IngestionInspector

router = APIRouter(
    prefix="/documents",
    tags=["documents"],
)


@router.post("/ingestion-jobs", response_model=IngestionBatchAcceptedResponse, status_code=202)
async def queue_ingestion_jobs(
    payload: IngestionBatchRequest,
    dispatcher: IngestionBatchDispatcher = Depends(get_ingestion_batch_dispatcher),
) -> IngestionBatchAcceptedResponse:
    """Queue normalized object URIs as Celery jobs without loading them in the API process."""
    batch = await dispatcher.dispatch(
        batch_id=payload.resolved_batch_id(),
        tenant_id=payload.tenant_id,
        kb_id=payload.kb_id,
        source_uris=payload.source_uris,
    )
    return IngestionBatchAcceptedResponse(
        batch_id=batch.batch_id,
        tenant_id=batch.tenant_id,
        kb_id=batch.kb_id,
        dispatch_strategy=dispatcher.name,
        jobs=[
            IngestionJobAcceptedResponse(
                ingestion_job_id=job.ingestion_job_id,
                event_id=job.event_id,
                source_uri=job.source_uri,
                sequence=job.sequence,
            )
            for job in batch.jobs
        ],
    )


@router.get("/ingestion-jobs/{ingestion_job_id}", response_model=IndexingOperationStatusResponse)
async def get_ingestion_job(
    ingestion_job_id: str,
    inspector: IngestionInspector = Depends(get_ingestion_inspector),
) -> IndexingOperationStatusResponse:
    return await inspector.status(ingestion_job_id)


@router.post(
    "/ingestion-jobs/{ingestion_job_id}/retry",
    response_model=IngestionJobRetryAcceptedResponse,
    status_code=202,
)
async def retry_ingestion_job(
    ingestion_job_id: str,
    dispatcher: IngestionBatchDispatcher = Depends(get_ingestion_batch_dispatcher),
) -> IngestionJobRetryAcceptedResponse:
    """Requeue a terminal job, resuming at the step where it died.

    Already-completed write stages are preserved so the re-run continues from the
    failed step (a full replay only happens when compensation rolled writes back).
    """
    job = await dispatcher.resume_failed(ingestion_job_id=ingestion_job_id)
    if job is None:
        raise ValidationError(
            "ingestion job must be failed, retryable, and fully compensated before retry"
        )
    return IngestionJobRetryAcceptedResponse(
        ingestion_job_id=job.ingestion_job_id,
        event_id=job.event_id,
        source_uri=job.source_uri,
        sequence=job.sequence,
    )


@router.get("/ingestion-jobs/{ingestion_job_id}/chunks", response_model=DocumentChunksResponse)
async def get_ingestion_job_chunks(
    ingestion_job_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    offset: str | None = Query(default=None),
    inspector: IngestionInspector = Depends(get_ingestion_inspector),
) -> DocumentChunksResponse:
    return await inspector.chunks(ingestion_job_id, limit=limit, offset=offset)


@router.get("/ingestion-jobs/{ingestion_job_id}/graph", response_model=DocumentGraphResponse)
async def get_ingestion_job_graph(
    ingestion_job_id: str,
    inspector: IngestionInspector = Depends(get_ingestion_inspector),
) -> DocumentGraphResponse:
    return await inspector.graph(ingestion_job_id)
