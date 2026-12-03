"""Composition root — production only.

Wires Celery (real Redis broker) and Redis-backed indexing operation checkpoints.
API and worker share durable Redis state; Redis must be reachable.
"""

from __future__ import annotations

from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.integrations.redis_operations import RedisIndexingOperationStore
from packages.modules.ingestion.integrations.tasks import (
    CeleryIngestionTaskQueue,
    IngestionTaskQueue,
)
from packages.modules.ingestion.services.batch_dispatcher import IngestionBatchDispatcher
from packages.modules.ingestion.services.indexing.operation_store import IndexingOperationStore


class Container:
    """Lazily builds and caches the object graph for one application instance."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._task_queue: IngestionTaskQueue | None = None
        self._batch_dispatcher: IngestionBatchDispatcher | None = None
        self._operation_store: IndexingOperationStore | None = None

    @property
    def settings(self) -> Settings:
        return self._settings

    async def close(self) -> None:
        """Close the Redis client owned by this application instance."""
        if isinstance(self._operation_store, RedisIndexingOperationStore):
            await self._operation_store.close()

    @property
    def task_queue(self) -> IngestionTaskQueue:
        if self._task_queue is None:
            self._task_queue = CeleryIngestionTaskQueue()
        return self._task_queue

    @property
    def operation_store(self) -> IndexingOperationStore:
        if self._operation_store is None:
            self._operation_store = RedisIndexingOperationStore.from_settings(self._settings)
        return self._operation_store

    def ingestion_batch_dispatcher(self) -> IngestionBatchDispatcher:
        if self._batch_dispatcher is None:
            self._batch_dispatcher = IngestionBatchDispatcher(
                task_queue=self.task_queue,
                operation_store=self.operation_store,
            )
        return self._batch_dispatcher
