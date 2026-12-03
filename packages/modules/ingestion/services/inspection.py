"""Read-only inspection of ingestion state and indexed documents."""

from packages.modules.ingestion.api.schemas import (
    ChunkView,
    DocumentChunksResponse,
    DocumentGraphResponse,
    GraphRelationshipView,
    IndexingOperationStatusResponse,
    StepView,
)
from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.core.errors import NotFoundError, ValidationError
from packages.modules.ingestion.integrations.graph_read import Neo4jSubgraphReader
from packages.modules.ingestion.integrations.qdrant_read import QdrantChunkReader
from packages.modules.ingestion.integrations.redis_operations import RedisIndexingOperationStore


def _document_coordinates(operation) -> tuple[str, str, str]:  # noqa: ANN001
    tenant_id = str(operation.command_payload.get("tenant_id") or "")
    if not (tenant_id and operation.document_id):
        raise ValidationError(
            "document is not indexed yet; chunk/graph views require a completed job"
        )
    return tenant_id, operation.kb_id, operation.document_id


class IngestionInspector:
    def __init__(self, settings: Settings):
        self._settings = settings

    async def status(self, ingestion_job_id: str) -> IndexingOperationStatusResponse:
        """Return durable progress so the document module can monitor an accepted job."""
        operation = await self._load_operation(ingestion_job_id)
        return IndexingOperationStatusResponse(
            ingestion_job_id=operation.operation_id,
            kb_id=operation.kb_id,
            source_uri=operation.source_uri,
            state=operation.state,
            document_id=operation.document_id,
            attempt_count=operation.attempt_count,
            last_error=operation.last_error,
            failure_stage=operation.failure_stage,
            retryable=operation.retryable,
            compensation_state=operation.compensation_state,
            chunk_count=operation.chunk_count,
            qdrant_point_count=operation.qdrant_point_count,
            graph_node_count=operation.graph_node_count,
            graph_relationship_count=operation.graph_relationship_count,
            steps=[StepView(**step.to_dict()) for step in operation.steps],
        )

    async def _load_operation(self, ingestion_job_id: str):
        """Load the indexing operation read-model or raise 404."""
        store = RedisIndexingOperationStore.from_settings(self._settings)
        try:
            operation = await store.get(operation_id=ingestion_job_id)
        finally:
            await store.close()
        if operation is None:
            raise NotFoundError(f"ingestion job {ingestion_job_id} not found")
        return operation

    async def chunks(
        self, ingestion_job_id: str, limit: int = 50, offset: str | None = None
    ) -> DocumentChunksResponse:
        """Read the indexed chunk content (from Qdrant) for a completed job, paginated."""
        operation = await self._load_operation(ingestion_job_id)
        tenant_id, kb_id, document_id = _document_coordinates(operation)
        reader = QdrantChunkReader.from_settings(self._settings)
        try:
            chunks, next_offset = await reader.scroll_document_chunks(
                collection=tenant_id,
                tenant_id=tenant_id,
                kb_id=kb_id,
                document_id=document_id,
                limit=limit,
                offset=offset,
            )
        finally:
            await reader.close()
        return DocumentChunksResponse(
            ingestion_job_id=ingestion_job_id,
            document_id=document_id,
            chunks=[ChunkView(**chunk) for chunk in chunks],
            next_offset=next_offset,
        )

    async def graph(self, ingestion_job_id: str) -> DocumentGraphResponse:
        """Read the Neo4j subgraph (document + chunks + relationships) for a completed job."""
        operation = await self._load_operation(ingestion_job_id)
        tenant_id, kb_id, document_id = _document_coordinates(operation)
        reader = Neo4jSubgraphReader.from_settings(self._settings)
        try:
            subgraph = await reader.read_document_subgraph(
                tenant_id=tenant_id,
                kb_id=kb_id,
                document_id=document_id,
            )
        finally:
            await reader.close()
        if subgraph is None:
            raise NotFoundError(f"no graph projection for ingestion job {ingestion_job_id}")
        return DocumentGraphResponse(
            ingestion_job_id=ingestion_job_id,
            document=subgraph["document"],
            chunks=subgraph["chunks"],
            relationships=[GraphRelationshipView(**rel) for rel in subgraph["relationships"]],
        )
