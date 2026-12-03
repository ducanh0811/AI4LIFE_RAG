"""Port used by indexing orchestration to persist saga checkpoints."""

from __future__ import annotations

from typing import Protocol

from packages.modules.ingestion.domain.indexing_operations import (
    CompensationState,
    IndexingOperation,
    IndexingStageState,
    StepRecord,
)


class IndexingOperationStore(Protocol):
    async def ping(self) -> None: ...

    async def get(self, *, operation_id: str) -> IndexingOperation | None: ...

    async def create_or_resume(
        self,
        *,
        operation_id: str,
        kb_id: str,
        source_uri: str,
        command_payload: dict[str, object],
    ) -> IndexingOperation: ...

    async def claim_for_processing(self, *, operation_id: str) -> IndexingOperation | None: ...

    async def record_document(
        self,
        *,
        operation_id: str,
        document_id: str,
    ) -> IndexingOperation: ...

    async def mark_stage(
        self,
        *,
        operation_id: str,
        stage: str,
        state: IndexingStageState = IndexingStageState.COMPLETED,
    ) -> IndexingOperation: ...

    async def mark_completed(
        self,
        *,
        operation_id: str,
        chunk_count: int | None = None,
        qdrant_point_count: int | None = None,
        graph_node_count: int | None = None,
        graph_relationship_count: int | None = None,
    ) -> IndexingOperation: ...

    async def mark_failed(
        self, *, operation_id: str, error: Exception, retryable: bool
    ) -> None: ...

    async def record_retryable_failure(self, *, operation_id: str, error: Exception) -> None: ...

    async def mark_compensation(
        self, *, operation_id: str, state: CompensationState
    ) -> IndexingOperation: ...

    async def retry_failed(self, *, operation_id: str) -> IndexingOperation | None: ...

    async def resume_failed(self, *, operation_id: str) -> IndexingOperation | None: ...

    async def record_step(self, *, operation_id: str, step: StepRecord) -> None: ...
