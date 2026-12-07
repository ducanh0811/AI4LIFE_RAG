"""Asynchronous normalized-document indexing endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request

from packages.modules.ingestion.api.schemas import (
    DocumentChunksResponse,
    DocumentGraphResponse,
    IndexingOperationStatusResponse,
    IngestionJobAcceptedResponse,
    IngestionJobRequest,
)
from packages.modules.ingestion.core.errors import ValidationError
from packages.modules.ingestion.deps import get_ingestion_dispatcher, get_ingestion_inspector
from packages.modules.ingestion.services.dispatcher import IngestionDispatcher
from packages.modules.ingestion.services.inspection import IngestionInspector

router = APIRouter(
    prefix="/documents",
    tags=["documents"],
)


@router.get("/sources")
async def sources(request: Request):
    from packages.modules.ingestion.services.sources import MarkdownSources

    return MarkdownSources(request.app.state.container.settings.data_dir).list()


@router.get("/source")
async def source(request: Request, source_uri: str):
    from packages.modules.ingestion.services.sources import MarkdownSources

    return await MarkdownSources(request.app.state.container.settings.data_dir).preview(source_uri)


@router.get("/current")
async def current(inspector: IngestionInspector = Depends(get_ingestion_inspector)):
    return inspector.current()


@router.get("/ingestion-jobs/{ingestion_job_id}/source")
async def snapshot(
    ingestion_job_id: str, inspector: IngestionInspector = Depends(get_ingestion_inspector)
):
    return inspector.source(ingestion_job_id)


@router.post("/ingestion-jobs", response_model=IngestionJobAcceptedResponse, status_code=202)
async def queue_ingestion_job(
    payload: IngestionJobRequest,
    dispatcher: IngestionDispatcher = Depends(get_ingestion_dispatcher),
) -> IngestionJobAcceptedResponse:
    job = await dispatcher.dispatch(
        source_uri=payload.source_uri, processing_profile=payload.processing_profile,
    )
    return IngestionJobAcceptedResponse(
        ingestion_job_id=job.ingestion_job_id, source_uri=job.source_uri
    )


@router.get("/ingestion-jobs/{ingestion_job_id}", response_model=IndexingOperationStatusResponse)
async def get_ingestion_job(
    ingestion_job_id: str,
    inspector: IngestionInspector = Depends(get_ingestion_inspector),
) -> IndexingOperationStatusResponse:
    return await inspector.status(ingestion_job_id)


@router.post(
    "/ingestion-jobs/{ingestion_job_id}/retry",
    response_model=IngestionJobAcceptedResponse,
    status_code=202,
)
async def retry_ingestion_job(
    ingestion_job_id: str,
    dispatcher: IngestionDispatcher = Depends(get_ingestion_dispatcher),
) -> IngestionJobAcceptedResponse:
    """Requeue a terminal job, resuming at the step where it died.

    Already-completed write stages are preserved so the re-run continues from the
    failed step (a full replay only happens when compensation rolled writes back).
    """
    job = await dispatcher.resume_failed(ingestion_job_id=ingestion_job_id)
    if job is None:
        raise ValidationError(
            "ingestion job must be failed, retryable, and fully compensated before retry"
        )
    return IngestionJobAcceptedResponse(
        ingestion_job_id=job.ingestion_job_id,
        source_uri=job.source_uri,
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
