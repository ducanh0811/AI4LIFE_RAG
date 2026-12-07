"""One normalized-document job through chunking, encoding, and both indexes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from time import perf_counter
from typing import Protocol

from packages.logging import get_logger
from packages.modules.ingestion.api.schemas import NormalizedDocumentRequest
from packages.modules.ingestion.core.config import Settings, get_settings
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
from packages.modules.ingestion.integrations.storage import resolve_source_path
from packages.modules.ingestion.services.chunking.book_source import (
    BOOK_PROFILE,
    resolve_processing_profile,
)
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
    def delete_document(self, *, operation_id: str | None = None) -> None: ...


class GraphIndexWriter(Protocol):
    def upsert(self, projection: GraphProjection) -> None: ...
    def delete_document(self, *, operation_id: str | None = None) -> None: ...


@dataclass(frozen=True)
class IngestionJobCommand:
    ingestion_job_id: str
    source_uri: str
    attempt: int = 0
    processing_profile: str = "auto"

    @classmethod
    def from_payload(cls, payload: dict[str, object]) -> IngestionJobCommand:
        required = ("ingestion_job_id", "source_uri")
        if any(
            not isinstance(payload.get(key), str) or not payload[key].strip() for key in required
        ):
            raise ValueError("ingestion_job_id and source_uri must be nonblank strings")
        attempt = payload.get("attempt", 0)
        if type(attempt) is not int or attempt < 0:
            raise ValueError("ingestion attempt must be a non-negative integer")
        profile = payload.get("processing_profile", "auto")
        if not isinstance(profile, str) or profile not in {"auto", "default", BOOK_PROFILE}:
            raise ValueError("Invalid processing profile")
        return cls(
            ingestion_job_id=payload["ingestion_job_id"],
            source_uri=payload["source_uri"],
            attempt=attempt,
            processing_profile=profile,
        )

    def as_payload(self) -> dict[str, object]:
        return {
            "ingestion_job_id": self.ingestion_job_id,
            "source_uri": self.source_uri,
            "attempt": self.attempt,
            **({"processing_profile": self.processing_profile} if self.processing_profile != "auto" else {}),
        }


@dataclass(frozen=True)
class IngestionJobResult:
    ingestion_job_id: str
    source_uri: str
    chunk_count: int
    qdrant_point_ids: tuple[str, ...]
    graph_node_count: int
    graph_relationship_count: int

    def as_dict(self) -> dict[str, object]:
        from dataclasses import asdict

        result = asdict(self)
        result["qdrant_point_ids"] = list(self.qdrant_point_ids)
        return result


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
        artifacts=None,
        book_preparer=None,
        settings: Settings | None = None,
    ) -> None:
        self._reader = reader
        self._artifacts = artifacts
        self._book_preparer = book_preparer
        self._settings = settings or get_settings()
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
        if self._artifacts:
            with self._artifacts.lock():
                return await self._process(command)
        return await self._process(command)

    async def _process(self, command: IngestionJobCommand) -> IngestionJobResult | None:
        context = IngestionLogContext.from_command(command)
        total_started_at = perf_counter()
        self._stage_logger.event("ingestion.job.started", context)
        operation = await self._operation_store.create_or_resume(
            operation_id=command.ingestion_job_id,
            source_uri=command.source_uri,
            command_payload=command.as_payload(),
        )
        claimed_operation = await self._operation_store.claim_for_processing(
            operation_id=command.ingestion_job_id
        )
        if claimed_operation is None:
            if self._artifacts and operation.state == "completed":
                current = self._artifacts.current()
                stored = self._artifacts.result(command.ingestion_job_id)
                if current and current["ingestion_job_id"] == command.ingestion_job_id and stored:
                    self._artifacts.complete(command.ingestion_job_id, stored)
            self._stage_logger.event("ingestion.job.skipped", context, reason="not_claimed")
            return None
        operation = claimed_operation
        context = replace(context, attempt=operation.attempt_count)
        stage = "source.read"
        stage_started_at = await self._stage_logger.stage_started(stage, context)
        mutating = False
        try:
            saved = self._artifacts.snapshot(command.ingestion_job_id) if self._artifacts else None
            if saved is None:
                document = await self._reader.read(command.source_uri)
                if self._artifacts:
                    self._artifacts.snapshot(command.ingestion_job_id, document.text)
            else:
                document = NormalizedDocumentRequest(text=saved)
            await self._stage_logger.stage_completed(
                stage,
                context,
                stage_started_at,
                normalized_text_bytes=len(document.text.encode("utf-8")),
            )
            stage = "chunking"
            stage_started_at = await self._stage_logger.stage_started(stage, context)
            normalized_text = self._normalized_text(document, command)
            profile = resolve_processing_profile(
                resolve_source_path(command.source_uri, self._settings.data_dir),
                command.processing_profile, data_root=self._settings.data_dir,
            )
            preparation_metadata = {
                "processing_profile": profile,
                "source_hash": sha256(document.text.encode()).hexdigest(),
                "enrichment_enabled": profile == BOOK_PROFILE and self._settings.book_enrichment_enabled,
            }
            normalized_text = replace(normalized_text, metadata={
                **normalized_text.metadata, **preparation_metadata,
            })
            prepared = None
            if profile == BOOK_PROFILE:
                if self._book_preparer is None:
                    raise ValueError("Book LLM preparation must be configured for this processing profile")
                prepared = await self._book_preparer.prepare(normalized_text)
                chunking_result = prepared.chunking
            else:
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
            search_documents = prepared.search_documents if prepared else self._search_enricher.enrich(
                section_tree, source_snapshot=document.text
            )
            if self._artifacts:
                self._artifacts.prepare(
                    command.ingestion_job_id,
                    {
                        **preparation_metadata,
                        "source_uri": command.source_uri,
                        "text": document.text,
                        "chunk_count": len(search_documents),
                        "fallback_counts": dict(chunking_result.fallback_counts),
                        "chunks": [
                            dict(
                                item.metadata,
                                point_id=IndexingBundleBuilder._qdrant_point_id(item.id),
                                source_text=item.source_text,
                                search_text=item.search_text,
                            )
                            for item in search_documents
                        ],
                    },
                )
            await self._stage_logger.stage_completed(
                stage, context, stage_started_at, search_document_count=len(search_documents)
            )

            stage = "index_bundle"
            stage_started_at = await self._stage_logger.stage_started(stage, context)
            bundle = self._bundle_builder.build(
                section_tree=section_tree,
                search_documents=search_documents,
                dense_encoder=self._dense_encoder,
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
            if self._artifacts:
                current = self._artifacts.current()
                if current and current["ingestion_job_id"] != command.ingestion_job_id:
                    for write_stage in ("qdrant", "neo4j_projection"):
                        operation = await self._operation_store.mark_stage(
                            operation_id=command.ingestion_job_id,
                            stage=write_stage,
                            state=IndexingStageState.PENDING,
                        )
                self._artifacts.begin(command.ingestion_job_id)
                mutating = True
            stage_started_at = await self._stage_logger.stage_started(stage, context)
            if operation.qdrant_state != IndexingStageState.COMPLETED:
                if points:
                    self._vector_writer.upsert(points)
                else:
                    self._vector_writer.delete_document()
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
            if self._artifacts:
                self._artifacts.complete(
                    command.ingestion_job_id,
                    {
                        **preparation_metadata,
                        "source_uri": command.source_uri,
                        "text": document.text,
                        "chunks": [dict(point.payload, point_id=point.id) for point in points],
                        "fallback_counts": dict(chunking_result.fallback_counts),
                        "chunk_count": len(points),
                        "graph_node_count": len(projection.nodes),
                        "graph_relationship_count": len(projection.relationships),
                    },
                )
            await self._operation_store.mark_completed(
                operation_id=command.ingestion_job_id,
                chunk_count=len(bundle.chunks),
                qdrant_point_count=len(points),
                graph_node_count=len(projection.nodes),
                graph_relationship_count=len(projection.relationships),
            )
        except Exception as exc:
            if self._artifacts and mutating:
                try:
                    durable = await self._operation_store.get(operation_id=command.ingestion_job_id)
                except Exception:
                    durable = None
                if durable and durable.state == "completed":
                    stored = self._artifacts.result(command.ingestion_job_id)
                    if stored:
                        self._artifacts.complete(command.ingestion_job_id, stored)
                        return IngestionJobResult(
                            ingestion_job_id=command.ingestion_job_id,
                            source_uri=command.source_uri,
                            chunk_count=len(points),
                            qdrant_point_ids=tuple(p.id for p in points),
                            graph_node_count=len(projection.nodes),
                            graph_relationship_count=len(projection.relationships),
                        )
                self._artifacts.begin(command.ingestion_job_id)
            stage = getattr(exc, "ingestion_stage", stage)
            await self._stage_logger.stage_failed(stage, context, stage_started_at, exc)
            # The task lifecycle owns durable failure state. Preserve the exact
            # pipeline stage on the original exception so it can be persisted
            # without changing retry classification or exception semantics.
            exc.ingestion_stage = stage  # type: ignore[attr-defined]
            raise

        self._stage_logger.event(
            "ingestion.job.completed",
            context,
            chunk_count=len(bundle.chunks),
            duration_ms=round((perf_counter() - total_started_at) * 1000, 2),
        )
        return IngestionJobResult(
            ingestion_job_id=command.ingestion_job_id,
            source_uri=command.source_uri,
            chunk_count=len(bundle.chunks),
            qdrant_point_ids=tuple(point.id for point in points),
            graph_node_count=len(projection.nodes),
            graph_relationship_count=len(projection.relationships),
        )

    async def close(self):
        if self._book_preparer is not None:
            await self._book_preparer.close()

    @staticmethod
    def _normalized_text(
        document: NormalizedDocumentRequest, command: IngestionJobCommand
    ) -> NormalizedText:
        return NormalizedText(
            text=document.text,
            metadata={
                "source_uri": command.source_uri,
                "ingestion_job_id": command.ingestion_job_id,
            },
        )
