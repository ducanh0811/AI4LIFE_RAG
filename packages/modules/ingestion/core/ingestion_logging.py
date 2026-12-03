"""Safe, structured lifecycle logging for asynchronous ingestion jobs."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from packages.modules.ingestion.domain.indexing_operations import StepRecord, StepStatus

# Maps each fine-grained stage to the parent step the dashboard groups it under.
_STAGE_GROUP = {
    "extract": "extract",
    "source.read": "read",
    "chunking": "chunk",
    "section_tree": "chunk",
    "search_enrichment": "chunk",
    "index_bundle": "embed",
    "index_projection": "embed",
    "qdrant.upsert": "qdrant",
    "neo4j.upsert": "neo4j",
}

# Async callback that persists one sub-step record for a job.
StepSink = Callable[[str, StepRecord], Awaitable[None]]

_FORBIDDEN_METRIC_NAMES = frozenset(
    {
        "content",
        "document_text",
        "embedding",
        "metadata",
        "payload",
        "raw_value",
        "sparse_text",
        "text",
        "vector",
    }
)


@dataclass(frozen=True)
class IngestionLogContext:
    """Correlation fields safe to emit from API, Celery, and indexing stages."""

    batch_id: str | None = None
    kb_id: str | None = None
    event_id: str | None = None
    ingestion_job_id: str | None = None
    source_uri: str | None = None
    document_id: str | None = None
    sequence: int | None = None
    attempt: int | None = None

    @classmethod
    def from_event(cls, payload: Mapping[str, object]) -> IngestionLogContext:
        return cls(
            batch_id=_as_optional_str(payload.get("batch_id")),
            kb_id=_as_optional_str(payload.get("kb_id")),
            event_id=_as_optional_str(payload.get("event_id")),
            ingestion_job_id=_as_optional_str(payload.get("ingestion_job_id")),
            source_uri=_as_optional_str(payload.get("source_uri")),
            sequence=_as_optional_int(payload.get("sequence")),
            attempt=_as_optional_int(payload.get("attempt")),
        )

    @classmethod
    def from_command(cls, command: Any) -> IngestionLogContext:
        return cls(
            batch_id=_as_optional_str(command.batch_id),
            kb_id=_as_optional_str(command.kb_id),
            event_id=_as_optional_str(command.event_id),
            ingestion_job_id=_as_optional_str(command.ingestion_job_id),
            source_uri=_as_optional_str(command.source_uri),
            sequence=_as_optional_int(command.sequence),
            attempt=_as_optional_int(command.attempt),
        )

    def as_fields(self) -> dict[str, object]:
        return {
            key: value
            for key, value in {
                "batch_id": self.batch_id,
                "kb_id": self.kb_id,
                "event_id": self.event_id,
                "ingestion_job_id": self.ingestion_job_id,
                "source_uri": self.source_uri,
                "document_id": self.document_id,
                "sequence": self.sequence,
                "attempt": self.attempt,
            }.items()
            if value is not None
        }


class IngestionStageLogger:
    """Emit safe lifecycle events without document bodies or vector values.

    When a ``step_sink`` is bound the stage methods also persist a per-sub-step
    timeline record (status + timing + tokens) so the monitoring dashboard can
    show a job's real nested steps and resume context. Persisting is best-effort
    and lives behind the sink, which must swallow its own errors.
    """

    def __init__(self, logger: Any, *, step_sink: StepSink | None = None) -> None:
        self._logger = logger
        self.step_sink = step_sink

    def event(
        self,
        name: str,
        context: IngestionLogContext,
        **metrics: object,
    ) -> None:
        self._logger.info(name, **_log_fields(context, metrics))

    async def stage_started(self, stage: str, context: IngestionLogContext) -> float:
        started_at = perf_counter()
        self._logger.info("ingestion.stage", stage=stage, status="started", **context.as_fields())
        await self._record(
            context,
            StepRecord(
                name=stage,
                group=_STAGE_GROUP.get(stage, stage),
                status=StepStatus.RUNNING,
                started_at_ms=round(time.time() * 1000),
            ),
        )
        return started_at

    async def stage_completed(
        self,
        stage: str,
        context: IngestionLogContext,
        started_at: float,
        **metrics: object,
    ) -> None:
        duration_ms = round((perf_counter() - started_at) * 1000, 2)
        self._logger.info(
            "ingestion.stage",
            stage=stage,
            status="completed",
            duration_ms=duration_ms,
            **_log_fields(context, metrics),
        )
        now_ms = round(time.time() * 1000)
        await self._record(
            context,
            StepRecord(
                name=stage,
                group=_STAGE_GROUP.get(stage, stage),
                status=StepStatus.COMPLETED,
                started_at_ms=now_ms - round(duration_ms),
                ended_at_ms=now_ms,
                duration_ms=duration_ms,
                detail=_step_detail(metrics),
            ),
        )

    async def stage_failed(
        self,
        stage: str,
        context: IngestionLogContext,
        started_at: float,
        error: Exception,
    ) -> None:
        duration_ms = round((perf_counter() - started_at) * 1000, 2)
        self._logger.warning(
            "ingestion.stage",
            stage=stage,
            status="failed",
            duration_ms=duration_ms,
            error_type=type(error).__name__,
            **context.as_fields(),
        )
        now_ms = round(time.time() * 1000)
        await self._record(
            context,
            StepRecord(
                name=stage,
                group=_STAGE_GROUP.get(stage, stage),
                status=StepStatus.FAILED,
                started_at_ms=now_ms - round(duration_ms),
                ended_at_ms=now_ms,
                duration_ms=duration_ms,
                detail=type(error).__name__,
            ),
        )

    async def record_step(self, context: IngestionLogContext, step: StepRecord) -> None:
        """Persist a sub-step that does not correspond to a timed stage call."""
        await self._record(context, step)

    async def _record(self, context: IngestionLogContext, step: StepRecord) -> None:
        if self.step_sink is None or not context.ingestion_job_id:
            return
        await self.step_sink(context.ingestion_job_id, step)


def _step_detail(metrics: Mapping[str, object], *, limit: int = 180) -> str | None:
    """Compact, body-free one-line summary of a stage's metrics for the UI."""
    parts = [
        f"{key}={value}"
        for key, value in metrics.items()
        if value is not None and not isinstance(value, (dict, list))
    ]
    if not parts:
        return None
    return ", ".join(parts)[:limit]


def _safe_metrics(metrics: Mapping[str, object]) -> dict[str, object]:
    forbidden = sorted(set(metrics).intersection(_FORBIDDEN_METRIC_NAMES))
    if forbidden:
        raise ValueError(f"ingestion log metrics must not contain sensitive fields: {forbidden}")
    return dict(metrics)


def _log_fields(context: IngestionLogContext, metrics: Mapping[str, object]) -> dict[str, object]:
    """Combine safe metrics with correlation fields without duplicate kwargs.

    Context values are canonical for job identity.  A caller may repeat one of
    them after enriching its context; retain the context value so structured
    logging never turns that harmless duplication into a failed Celery task.
    """
    fields = context.as_fields()
    safe_metrics = _safe_metrics(metrics)
    return fields | {key: value for key, value in safe_metrics.items() if key not in fields}


def _as_optional_str(value: object) -> str | None:
    return str(value) if value is not None else None


def _as_optional_int(value: object) -> int | None:
    return value if isinstance(value, int) else None
