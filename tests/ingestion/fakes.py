"""Test-only indexing store and deterministic encoder."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from packages.modules.ingestion.domain.indexing_operations import (
    CompensationState,
    IndexingOperation,
    IndexingOperationState,
    IndexingStageState,
    StepRecord,
    upsert_step,
)


class InMemoryIndexingOperationStore:
    """Non-durable fallback for isolated unit tests only."""

    def __init__(self) -> None:
        self._operations: dict[str, IndexingOperation] = {}

    async def ping(self) -> None:
        return None

    async def get(self, *, operation_id: str) -> IndexingOperation | None:
        return self._operations.get(operation_id)

    async def create_or_resume(
        self,
        *,
        operation_id: str,
        kb_id: str,
        source_uri: str,
        command_payload: dict[str, object],
    ) -> IndexingOperation:
        existing = self._operations.get(operation_id)
        if existing is not None:
            return existing
        operation = IndexingOperation(
            operation_id=operation_id,
            kb_id=kb_id,
            source_uri=source_uri,
            command_payload=dict(command_payload),
            state=IndexingOperationState.PENDING,
        )
        self._operations[operation_id] = operation
        return operation

    async def claim_for_processing(self, *, operation_id: str) -> IndexingOperation | None:
        current = self._operations.get(operation_id)
        if (
            current is None
            or not current.retryable
            or current.state
            not in {
                IndexingOperationState.PENDING,
                IndexingOperationState.PROCESSING,
            }
        ):
            return None
        operation = replace(current, state=IndexingOperationState.PROCESSING)
        self._operations[operation_id] = operation
        return operation

    async def record_document(self, *, operation_id: str, document_id: str) -> IndexingOperation:
        current = self._operations[operation_id]
        if current.document_id is not None and current.document_id != document_id:
            raise ValueError("operation source resolved to a different document")
        operation = replace(current, document_id=document_id)
        self._operations[operation_id] = operation
        return operation

    async def mark_stage(
        self,
        *,
        operation_id: str,
        stage: str,
        state: IndexingStageState = IndexingStageState.COMPLETED,
    ) -> IndexingOperation:
        field = {"qdrant": "qdrant_state", "neo4j_projection": "neo4j_projection_state"}.get(stage)
        if field is None:
            raise ValueError(f"unsupported indexing operation stage: {stage}")
        operation = replace(self._operations[operation_id], **{field: state})
        self._operations[operation_id] = operation
        return operation

    async def mark_completed(
        self,
        *,
        operation_id: str,
        chunk_count: int | None = None,
        qdrant_point_count: int | None = None,
        graph_node_count: int | None = None,
        graph_relationship_count: int | None = None,
    ) -> IndexingOperation:
        current = self._operations[operation_id]
        operation = replace(
            current,
            state=IndexingOperationState.COMPLETED,
            last_error=None,
            failure_stage=None,
            chunk_count=chunk_count if chunk_count is not None else current.chunk_count,
            qdrant_point_count=(
                qdrant_point_count if qdrant_point_count is not None else current.qdrant_point_count
            ),
            graph_node_count=(
                graph_node_count if graph_node_count is not None else current.graph_node_count
            ),
            graph_relationship_count=(
                graph_relationship_count
                if graph_relationship_count is not None
                else current.graph_relationship_count
            ),
        )
        self._operations[operation_id] = operation
        return operation

    async def mark_failed(self, *, operation_id: str, error: Exception, retryable: bool) -> None:
        current = self._operations.get(operation_id)
        if current is not None:
            self._operations[operation_id] = replace(
                current,
                state=IndexingOperationState.FAILED,
                attempt_count=current.attempt_count + 1,
                last_error=type(error).__name__,
                failure_stage=getattr(error, "ingestion_stage", None),
                retryable=retryable,
            )

    async def record_retryable_failure(self, *, operation_id: str, error: Exception) -> None:
        current = self._operations.get(operation_id)
        if current is not None:
            self._operations[operation_id] = replace(
                current,
                state=IndexingOperationState.PENDING,
                attempt_count=current.attempt_count + 1,
                last_error=type(error).__name__,
                retryable=True,
            )

    async def mark_compensation(
        self, *, operation_id: str, state: CompensationState
    ) -> IndexingOperation:
        operation = replace(self._operations[operation_id], compensation_state=state)
        self._operations[operation.operation_id] = operation
        return operation

    async def retry_failed(self, *, operation_id: str) -> IndexingOperation | None:
        current = self._operations.get(operation_id)
        if (
            current is None
            or not current.retryable
            or current.state != IndexingOperationState.FAILED
            or current.compensation_state
            not in {CompensationState.NOT_REQUIRED, CompensationState.COMPLETED}
        ):
            return None
        operation = replace(
            current,
            state=IndexingOperationState.PENDING,
            qdrant_state=IndexingStageState.PENDING,
            neo4j_projection_state=IndexingStageState.PENDING,
            last_error=None,
            failure_stage=None,
            compensation_state=CompensationState.NOT_REQUIRED,
        )
        self._operations[operation.operation_id] = operation
        return operation

    async def resume_failed(self, *, operation_id: str) -> IndexingOperation | None:
        """Requeue a failed job, resuming at the failed step.

        Already-completed write stages are preserved so the re-run skips them and
        continues where it died. Only when compensation rolled the writes back are
        the stage states reset to a full replay.
        """
        current = self._operations.get(operation_id)
        if (
            current is None
            or not current.retryable
            or current.state != IndexingOperationState.FAILED
            or current.compensation_state
            not in {CompensationState.NOT_REQUIRED, CompensationState.COMPLETED}
        ):
            return None
        rolled_back = current.compensation_state == CompensationState.COMPLETED
        operation = replace(
            current,
            state=IndexingOperationState.PENDING,
            last_error=None,
            failure_stage=None,
            compensation_state=CompensationState.NOT_REQUIRED,
            **(
                {
                    "qdrant_state": IndexingStageState.PENDING,
                    "neo4j_projection_state": IndexingStageState.PENDING,
                }
                if rolled_back
                else {}
            ),
        )
        self._operations[operation.operation_id] = operation
        return operation

    async def record_step(self, *, operation_id: str, step: StepRecord) -> None:
        current = self._operations.get(operation_id)
        if current is None:
            return
        steps = upsert_step(current.steps, step)
        self._operations[operation_id] = replace(current, steps=steps)


class MockDenseEncoder:
    """Return the same fixed vector for every text during pipeline development."""

    name = "mock-dense-encoder-v1"

    def __init__(self, dimension: int = 8, value: float = 0.125) -> None:
        if dimension < 1:
            raise ValueError("dimension must be at least 1")
        self._vector = (float(value),) * dimension

    def encode(self, text: str) -> tuple[float, ...]:
        """Accept text now; intentionally ignore it until a real model is wired."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return self._vector

    def encode_many(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        return tuple(self.encode(text) for text in texts)
