"""Framework-free lifecycle state for one asynchronous indexing operation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum


class IndexingOperationState(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class IndexingStageState(StrEnum):
    PENDING = "pending"
    COMPLETED = "completed"


class StepStatus(StrEnum):
    """Fine-grained lifecycle of one observable sub-step within a job."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class StepRecord:
    """One observable sub-step of a job, surfaced to the monitoring dashboard.

    ``group`` is the parent step the sub-step belongs to (so the UI can nest a
    job's many sub-steps under a handful of phases). ``detail`` is a short,
    body-free metric summary. This timeline contains no estimated token/cost data.
    """

    name: str
    group: str
    status: StepStatus
    started_at_ms: int | None = None
    ended_at_ms: int | None = None
    duration_ms: float | None = None
    detail: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "group": self.group,
            "status": str(self.status),
            "started_at_ms": self.started_at_ms,
            "ended_at_ms": self.ended_at_ms,
            "duration_ms": self.duration_ms,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> StepRecord:
        def _opt_int(key: str) -> int | None:
            raw = value.get(key)
            return int(raw) if isinstance(raw, (int, float)) else None

        duration = value.get("duration_ms")
        return cls(
            name=str(value.get("name") or ""),
            group=str(value.get("group") or ""),
            status=StepStatus(str(value.get("status") or "pending")),
            started_at_ms=_opt_int("started_at_ms"),
            ended_at_ms=_opt_int("ended_at_ms"),
            duration_ms=float(duration) if isinstance(duration, (int, float)) else None,
            detail=(str(value["detail"]) if value.get("detail") is not None else None),
        )


def upsert_step(steps: tuple[StepRecord, ...], step: StepRecord) -> tuple[StepRecord, ...]:
    """Insert or replace a sub-step by name, preserving stable order."""
    merged: list[StepRecord] = []
    replaced = False
    for existing in steps:
        if existing.name == step.name:
            merged.append(step)
            replaced = True
        else:
            merged.append(existing)
    if not replaced:
        merged.append(step)
    return tuple(merged)


class CompensationState(StrEnum):
    """Terminal rollback progress for a failed indexing operation."""

    NOT_REQUIRED = "not_required"
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True)
class IndexingOperation:
    """Durable progress of one idempotent source-URI indexing operation."""

    operation_id: str
    kb_id: str
    source_uri: str
    command_payload: Mapping[str, object]
    state: IndexingOperationState
    qdrant_state: IndexingStageState = IndexingStageState.PENDING
    neo4j_projection_state: IndexingStageState = IndexingStageState.PENDING
    document_id: str | None = None
    attempt_count: int = 0
    last_error: str | None = None
    failure_stage: str | None = None
    retryable: bool = True
    compensation_state: CompensationState = CompensationState.NOT_REQUIRED
    # Result read-model, populated on successful completion so callers (and the
    # frontend) can see what was indexed without querying Qdrant/Neo4j directly.
    chunk_count: int | None = None
    qdrant_point_count: int | None = None
    graph_node_count: int | None = None
    graph_relationship_count: int | None = None
    # Observable per-sub-step timeline (status + timing + tokens) for the
    # monitoring dashboard. Recorded best-effort as the job runs; never load-bearing
    # for the saga (the stage states above remain authoritative for resume).
    steps: tuple[StepRecord, ...] = field(default_factory=tuple)
