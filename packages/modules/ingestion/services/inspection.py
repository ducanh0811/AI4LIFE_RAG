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


class IngestionInspector:
    def __init__(self, settings: Settings):
        self._settings = settings

    def artifacts(self):
        from packages.modules.ingestion.integrations.artifacts import IngestionArtifacts

        return IngestionArtifacts(self._settings.artifacts_dir)

    def current(self):
        store = self.artifacts()
        current = store.current()
        if not current:
            raise NotFoundError("No file has been indexed yet")
        result = store.result(current["ingestion_job_id"]) or {}
        return {
            **current,
            "source_uri": result.get("source_uri"),
            "chunk_count": result.get("chunk_count"),
            "processing_profile": result.get("processing_profile", "default"),
            "source_hash": result.get("source_hash"),
            "enrichment_enabled": result.get("enrichment_enabled", False),
        }

    def source(self, ingestion_job_id):
        store = self.artifacts()
        text = store.snapshot(ingestion_job_id)
        if text is None:
            raise NotFoundError("Source snapshot not found")
        result = store.result(ingestion_job_id) or {}
        return {
            "ingestion_job_id": ingestion_job_id,
            "text": text,
            "source_uri": result.get("source_uri"),
            "fallback_counts": result.get("fallback_counts", {}),
            # Older workers wrote a result (including chunks) only on completion.
            "phase": result.get("phase", "indexed" if "chunks" in result else "source"),
            "chunk_count": result.get("chunk_count"),
            "semantic": store.semantic(ingestion_job_id),
        }

    async def status(self, ingestion_job_id: str) -> IndexingOperationStatusResponse:
        """Return durable progress so the document module can monitor an accepted job."""
        operation = await self._load_operation(ingestion_job_id)
        return IndexingOperationStatusResponse(
            ingestion_job_id=operation.operation_id,
            source_uri=operation.source_uri,
            state=operation.state,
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
            semantic_progress=self.artifacts().semantic(ingestion_job_id, include_source=False),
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
        stored = self.artifacts().result(ingestion_job_id)
        if stored:
            try:
                start = int(offset or "0")
                if start < 0:
                    raise ValueError()
            except ValueError as exc:
                raise ValidationError("Invalid chunk cursor") from exc
            ordered = sorted(stored["chunks"], key=lambda chunk: chunk["ordinal"])
            page = ordered[start : start + limit]
            return DocumentChunksResponse(
                ingestion_job_id=ingestion_job_id,
                chunks=[
                    ChunkView(
                        point_id=chunk["point_id"],
                        chunk_id=chunk["chunk_id"],
                        ordinal=chunk["ordinal"],
                        heading_path=chunk.get("heading_path") or [],
                        token_count=chunk.get("token_count"),
                        text=chunk["source_text"],
                        metadata=chunk,
                    )
                    for chunk in page
                ],
                next_offset=str(start + limit) if start + limit < len(ordered) else None,
            )
        operation = await self._load_operation(ingestion_job_id)
        if operation.state != "completed":
            raise ValidationError("inspection requires a completed ingestion job")
        reader = QdrantChunkReader.from_settings(self._settings)
        try:
            chunks, next_offset = await reader.scroll_document_chunks(
                collection=self._settings.qdrant_collection_name,
                ingestion_job_id=ingestion_job_id,
                limit=limit,
                offset=offset,
            )
        finally:
            await reader.close()
        return DocumentChunksResponse(
            ingestion_job_id=ingestion_job_id,
            chunks=[ChunkView(**chunk) for chunk in chunks],
            next_offset=next_offset,
        )

    async def graph(self, ingestion_job_id: str) -> DocumentGraphResponse:
        """Read the Neo4j subgraph (document + chunks + relationships) for a completed job."""
        current = self.artifacts().current()
        if current:
            if current["ingestion_job_id"] != ingestion_job_id or current["state"] != "ready":
                raise ValidationError("Graph is unavailable or replaced by another job")
        else:
            operation = await self._load_operation(ingestion_job_id)
            if operation.state != "completed":
                raise ValidationError("inspection requires a completed ingestion job")
        reader = Neo4jSubgraphReader.from_settings(self._settings)
        try:
            subgraph = await reader.read_document_subgraph(operation_id=ingestion_job_id)
        finally:
            await reader.close()
        if subgraph is None:
            raise NotFoundError(f"no graph projection for ingestion job {ingestion_job_id}")
        # Display metadata comes from the same job's immutable chunk artifact;
        # topology and relationships remain exactly as returned by Neo4j.
        stored = self.artifacts().result(ingestion_job_id) or {}
        metadata = {item["chunk_id"]: item for item in stored.get("chunks", [])}
        for node in subgraph["chunks"]:
            properties = node["properties"]
            chunk = metadata.get(properties.get("chunk_id"), {})
            for field in ("content_type", "heading_path", "chunking_strategy"):
                if field in chunk:
                    properties[field] = chunk[field]
        return DocumentGraphResponse(
            ingestion_job_id=ingestion_job_id,
            document=subgraph["document"],
            chunks=subgraph["chunks"],
            relationships=[GraphRelationshipView(**rel) for rel in subgraph["relationships"]],
        )
