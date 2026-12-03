"""Celery task dispatch integration for normalized-document indexing."""

from __future__ import annotations

from typing import Protocol

from packages.logging import get_logger
from packages.modules.ingestion.core.celery_app import celery_app
from packages.modules.ingestion.core.ingestion_logging import (
    IngestionLogContext,
    IngestionStageLogger,
)

logger = get_logger(__name__)
stage_logger = IngestionStageLogger(logger)


class IngestionTaskQueue(Protocol):
    def enqueue(self, *, payload: dict[str, object], task_id: str) -> None: ...


class CeleryIngestionTaskQueue:
    """Enqueue one indexing command; the Celery worker owns execution and retry."""

    task_name = "ingestion.process_normalized_document"

    def enqueue(self, *, payload: dict[str, object], task_id: str) -> None:
        celery_app.send_task(self.task_name, kwargs={"payload": payload}, task_id=task_id)
        stage_logger.event(
            "celery.queued",
            IngestionLogContext.from_event(payload),
            task_id=task_id,
            task_name=self.task_name,
        )
