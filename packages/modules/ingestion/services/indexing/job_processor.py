"""One normalized-document job through chunking, encoding, and both indexes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter
from typing import Protocol

from packages.logging import get_logger
from packages.modules.ingestion.api.schemas import NormalizedDocumentRequest
from packages.modules.ingestion.core.ingestion_logging import (
    IngestionLogContext,
    IngestionStageLogger,
)
from packages.modules.ingestion.domain.chunking import NormalizedText
from packages.modules.ingestion.domain.indexing import GraphProjection
from packages.modules.ingestion.domain.indexing_operations import (
    IndexingStageState,
    StepRecord,
)
from packages.modules.ingestion.domain.knowledge_bases import validate_kb_id, validate_tenant_id
from packages.modules.ingestion.services.chunking.router import ChunkingRouter
from packages.modules.ingestion.services.encoding.dense import DenseEncoder
from packages.modules.ingestion.services.indexing.bundle_builder import IndexingBundleBuilder
from packages.modules.ingestion.services.indexing.graph_projection_builder import (
    GraphProjectionBuilder,
)
from packages.modules.ingestion.services.indexing.index_point_builder import (
    IndexPoint,
    IndexPointBuilder,
)
from packages.modules.ingestion.services.indexing.operation_store import (
    IndexingOperationStore,
)
from packages.modules.ingestion.services.search_enrichment.enricher import SearchEnricher

logger = get_logger(__name__)


class NormalizedDocumentReader(Protocol):
    async def read(self, source_uri: str) -> NormalizedDocumentRequest: ...


class VectorIndexWriter(Protocol):
    def upsert(self, index_points: tuple[IndexPoint, ...]) -> None: ...

    def delete_document(
        self, *, kb_id: str, document_id: str, operation_id: str | None = None
    ) -> None: ...


class GraphIndexWriter(Protocol):
    def upsert(self, projection: GraphProjection) -> None: ...

    def delete_document(
        self, *, tenant_id: str, kb_id: str, document_id: str, operation_id: str | None = None
    ) -> None: ...


def _is_non_negative_int(value: object) -> bool:
    """Reject bools explicitly: ``isinstance(True, int)`` is True in Python."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


@dataclass(frozen=True)
class IngestionJobCommand:
    event_id: str
    batch_id: str
    tenant_id: str
    kb_id: str
    ingestion_job_id: str
    source_uri: str
    sequence: int
    attempt: int = 0

    @classmethod
    def from_payload(cls, payload: dict[str, object]) -> IngestionJobCommand:
        required = (
            "event_id",
            "batch_id",
            "tenant_id",
            "kb_id",
            "ingestion_job_id",
            "source_uri",
            "sequence",
        )
        missing = [field for field in required if field not in payload or payload[field] is None]
        if missing:
            raise ValueError(f"invalid ingestion task payload; missing={missing}")
        sequence = payload["sequence"]
        attempt = payload.get("attempt", 0)
        # bool is a subclass of int, so a JSON `true` would otherwise be accepted
        # here and silently become sequence 1, reordering the batch.
        if not _is_non_negative_int(sequence):
            raise ValueError("ingestion event sequence must be a non-negative integer")
        if not _is_non_negative_int(attempt):
            raise ValueError("ingestion event attempt must be a non-negative integer")
        return cls(
            event_id=str(payload["event_id"]),
            batch_id=str(payload["batch_id"]),
            tenant_id=validate_tenant_id(payload["tenant_id"]),
            kb_id=validate_kb_id(payload["kb_id"]),
            ingestion_job_id=str(payload["ingestion_job_id"]),
            source_uri=str(payload["source_uri"]),
            sequence=sequence,
            attempt=attempt,
        )

    def as_payload(self) -> dict[str, object]:
        return {
            "event_id": self.event_id,
            "batch_id": self.batch_id,
            "tenant_id": self.tenant_id,
            "kb_id": self.kb_id,
            "ingestion_job_id": self.ingestion_job_id,
            "source_uri": self.source_uri,
            "sequence": self.sequence,
            "attempt": self.attempt,
        }


@dataclass(frozen=True)
class IngestionJobResult:
    event_id: str
    batch_id: str
    tenant_id: str
    kb_id: str
    ingestion_job_id: str
    source_uri: str
    document_id: str
    chunk_count: int
    qdrant_point_ids: tuple[str, ...]
    graph_node_count: int
    graph_relationship_count: int

    def as_dict(self) -> dict[str, object]:
        return {
            "event_type": "document.ingest.completed",
            "event_id": self.event_id,
            "batch_id": self.batch_id,
            "tenant_id": self.tenant_id,
            "kb_id": self.kb_id,
            "ingestion_job_id": self.ingestion_job_id,
            "source_uri": self.source_uri,
            "document_id": self.document_id,
            "chunk_count": self.chunk_count,
            "qdrant_point_ids": list(self.qdrant_point_ids),
            "graph_node_count": self.graph_node_count,
            "graph_relationship_count": self.graph_relationship_count,
        }


class IngestionJobProcessor:
    """The only use case permitted to write both Qdrant and Neo4j for one URI."""

    def __init__(
        self,
        *,
        reader: NormalizedDocumentReader,
        dense_encoder: DenseEncoder,
        vector_writer: VectorIndexWriter,
        graph_writer: GraphIndexWriter,
        chunking_router: ChunkingRouter | None = None,
        search_enricher: SearchEnricher | None = None,
        bundle_builder: IndexingBundleBuilder | None = None,
        point_builder: IndexPointBuilder | None = None,
        graph_builder: GraphProjectionBuilder | None = None,
        operation_store: IndexingOperationStore,
        stage_logger: IngestionStageLogger | None = None,
    ) -> None:
        self._reader = reader
        self._dense_encoder = dense_encoder
        self._vector_writer = vector_writer
        self._graph_writer = graph_writer
        self._chunking_router = chunking_router or ChunkingRouter()
        self._search_enricher = search_enricher or SearchEnricher()
        self._bundle_builder = bundle_builder or IndexingBundleBuilder()
        self._point_builder = point_builder or IndexPointBuilder()
        self._graph_builder = graph_builder or GraphProjectionBuilder()
        self._operation_store = operation_store
        self._stage_logger = stage_logger or IngestionStageLogger(logger)
        # Persist the per-sub-step timeline through the operation store (best-effort;
        # the store's record_step swallows its own errors so telemetry never fails a job).
        if self._stage_logger.step_sink is None:
            self._stage_logger.step_sink = self._record_step_sink

    async def _record_step_sink(self, operation_id: str, step: StepRecord) -> None:
        await self._operation_store.record_step(operation_id=operation_id, step=step)

    async def process(self, command: IngestionJobCommand) -> IngestionJobResult | None:
        context = IngestionLogContext.from_command(command)
        total_started_at = perf_counter()
        self._stage_logger.event("ingestion.job.started", context)
        operation = await self._operation_store.create_or_resume(
            operation_id=command.ingestion_job_id,
            kb_id=command.kb_id,
            source_uri=command.source_uri,
            command_payload=command.as_payload(),
        )
        claimed_operation = await self._operation_store.claim_for_processing(
            operation_id=command.ingestion_job_id
        )
        if claimed_operation is None:
            self._stage_logger.event("ingestion.job.skipped", context, reason="not_claimed")
            return None
        operation = claimed_operation
        context = replace(context, attempt=operation.attempt_count)
        stage = "source.read"
        stage_started_at = await self._stage_logger.stage_started(stage, context)
        try:
            document = await self._reader.read(command.source_uri)
            if document.tenant_id != command.tenant_id:
                raise ValueError("ingestion tenant_id does not match normalized document")
            document_kb_id = document.metadata.get("kb_id")
            if document_kb_id is not None and document_kb_id != command.kb_id:
                raise ValueError("ingestion kb_id does not match normalized document")
            operation = await self._operation_store.record_document(
                operation_id=command.ingestion_job_id,
                document_id=document.document_id,
            )
            context = replace(
                context,
                document_id=document.document_id,
                attempt=operation.attempt_count,
            )
            await self._stage_logger.stage_completed(
                stage,
                context,
                stage_started_at,
                document_id=document.document_id,
                normalized_text_bytes=len(document.normalized.text.encode("utf-8")),
            )
            stage = "chunking"
            stage_started_at = await self._stage_logger.stage_started(stage, context)
            normalized_text = self._normalized_text(document, command)
            chunking_result = self._chunking_router.chunk(normalized_text)
            analysis = chunking_result.analysis
            markdown_total_tokens = analysis.profile.total_tokens if analysis else None
            await self._stage_logger.stage_completed(
                stage,
                context,
                stage_started_at,
                chunk_count=len(chunking_result.chunks),
                markdown_total_tokens=markdown_total_tokens,
                markdown_block_count=len(analysis.blocks) if analysis else None,
                markdown_heading_count=analysis.profile.heading_count if analysis else None,
                markdown_code_block_count=analysis.profile.code_block_count if analysis else None,
                markdown_table_count=analysis.profile.table_count if analysis else None,
                markdown_list_count=analysis.profile.list_count if analysis else None,
                markdown_fallback_counts=dict(chunking_result.fallback_counts),
                markdown_fallback_block_count=sum(chunking_result.fallback_counts.values()),
                markdown_block_router=True,
                markdown_semantic_input_eligible=False,
            )

            stage = "section_tree"
            stage_started_at = await self._stage_logger.stage_started(stage, context)
            # The router owns construction of the hierarchy. Rebuilding from a
            # flat chunk list would discard heading-only context nodes.
            section_tree = chunking_result.section_tree
            await self._stage_logger.stage_completed(
                stage,
                context,
                stage_started_at,
                section_count=sum(1 for _ in section_tree.iter_sections()),
                content_chunk_count=len(section_tree.content_chunks()),
            )

            stage = "search_enrichment"
            stage_started_at = await self._stage_logger.stage_started(stage, context)
            search_documents = self._search_enricher.enrich(section_tree)
            await self._stage_logger.stage_completed(
                stage, context, stage_started_at, search_document_count=len(search_documents)
            )

            stage = "index_bundle"
            stage_started_at = await self._stage_logger.stage_started(stage, context)
            bundle = self._bundle_builder.build(
                section_tree=section_tree,
                search_documents=search_documents,
                dense_encoder=self._dense_encoder,
                tenant_id=command.tenant_id,
                kb_id=command.kb_id,
            )
            dense_dimension = len(bundle.chunks[0].dense_vector) if bundle.chunks else 0
            await self._stage_logger.stage_completed(
                stage,
                context,
                stage_started_at,
                bundle_chunk_count=len(bundle.chunks),
                dense_dimension=dense_dimension,
            )

            stage = "index_projection"
            stage_started_at = await self._stage_logger.stage_started(stage, context)
            points = self._point_builder.build(bundle)
            projection = self._graph_builder.build(
                bundle,
                operation_id=command.ingestion_job_id,
            )
            await self._stage_logger.stage_completed(
                stage,
                context,
                stage_started_at,
                qdrant_point_count=len(points),
                graph_node_count=len(projection.nodes),
                graph_relationship_count=len(projection.relationships),
            )

            # Each write is idempotent, but the stores are eventually consistent.
            # A Celery retry replays Qdrant before merging Neo4j after a partial failure.
            stage = "qdrant.upsert"
            stage_started_at = await self._stage_logger.stage_started(stage, context)
            if operation.qdrant_state != IndexingStageState.COMPLETED:
                if points:
                    self._vector_writer.upsert(points)
                else:
                    self._vector_writer.delete_document(
                        kb_id=command.kb_id, document_id=bundle.document_id
                    )
                operation = await self._operation_store.mark_stage(
                    operation_id=command.ingestion_job_id,
                    stage="qdrant",
                )
            await self._stage_logger.stage_completed(
                stage, context, stage_started_at, qdrant_point_count=len(points)
            )

            stage = "neo4j.upsert"
            stage_started_at = await self._stage_logger.stage_started(stage, context)
            if operation.neo4j_projection_state != IndexingStageState.COMPLETED:
                self._graph_writer.upsert(projection)
                operation = await self._operation_store.mark_stage(
                    operation_id=command.ingestion_job_id,
                    stage="neo4j_projection",
                )
            await self._stage_logger.stage_completed(
                stage,
                context,
                stage_started_at,
                graph_node_count=len(projection.nodes),
                graph_relationship_count=len(projection.relationships),
            )
            await self._operation_store.mark_completed(
                operation_id=command.ingestion_job_id,
                chunk_count=len(bundle.chunks),
                qdrant_point_count=len(points),
                graph_node_count=len(projection.nodes),
                graph_relationship_count=len(projection.relationships),
            )
        except Exception as exc:
            await self._stage_logger.stage_failed(stage, context, stage_started_at, exc)
            # The task lifecycle owns durable failure state. Preserve the exact
            # pipeline stage on the original exception so it can be persisted
            # without changing retry classification or exception semantics.
            exc.ingestion_stage = stage  # type: ignore[attr-defined]
            raise

        self._stage_logger.event(
            "ingestion.job.completed",
            context,
            document_id=bundle.document_id,
            chunk_count=len(bundle.chunks),
            duration_ms=round((perf_counter() - total_started_at) * 1000, 2),
        )
        return IngestionJobResult(
            event_id=command.event_id,
            batch_id=command.batch_id,
            tenant_id=command.tenant_id,
            kb_id=command.kb_id,
            ingestion_job_id=command.ingestion_job_id,
            source_uri=command.source_uri,
            document_id=bundle.document_id,
            chunk_count=len(bundle.chunks),
            qdrant_point_ids=tuple(point.id for point in points),
            graph_node_count=len(projection.nodes),
            graph_relationship_count=len(projection.relationships),
        )

    @staticmethod
    def _normalized_text(
        document: NormalizedDocumentRequest, command: IngestionJobCommand
    ) -> NormalizedText:
        source = document.source
        return NormalizedText(
            tenant_id=document.tenant_id,
            document_id=document.document_id,
            text=document.normalized.text,
            content_hash=document.normalized.content_hash,
            language=document.language,
            metadata={
                # Upstream token_usage is document-level metadata; it must not flow into chunk
                # payloads / Neo4j node properties, where a dict value is rejected.
                **{key: value for key, value in document.metadata.items() if key != "token_usage"},
                "tenant_id": document.tenant_id,
                "source_uri": command.source_uri,
                "ingestion_job_id": command.ingestion_job_id,
                "source_connector": source.connector,
                "source_storage_uri": source.storage_uri,
                "source_original_uri": source.original_uri,
                "normalization_version": document.normalized.normalization_version,
                "doc_type": document.doc_type,
            },
        )
