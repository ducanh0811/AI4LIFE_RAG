"""Minimal single-file ingestion contracts."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from packages.modules.ingestion.domain.sources import parse_local_uri


class NormalizedDocumentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("text cannot be blank")
        return value


class IngestionJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_uri: str = Field(min_length=1)
    processing_profile: Literal["auto", "default", "industrial_networks_llm_v1"] = "auto"

    @field_validator("source_uri")
    @classmethod
    def local_source(cls, value):
        parse_local_uri(value)
        return value


class IngestionJobAcceptedResponse(BaseModel):
    ingestion_job_id: str
    source_uri: str
    status: str = "queued"


class StepView(BaseModel):
    """One observable sub-step of a job for the monitoring dashboard timeline."""

    name: str
    group: str
    status: Literal["pending", "running", "completed", "failed", "skipped"]
    started_at_ms: int | None = None
    ended_at_ms: int | None = None
    duration_ms: float | None = None
    detail: str | None = None


class IndexingOperationStatusResponse(BaseModel):
    """Safe progress view for the module that submitted an indexing job."""

    ingestion_job_id: str
    source_uri: str
    state: Literal["pending", "processing", "completed", "failed"]
    attempt_count: int
    last_error: str | None = None
    failure_stage: str | None = None
    retryable: bool
    compensation_state: Literal["not_required", "pending", "completed", "failed"]
    # Result read-model, present once the job has completed.
    chunk_count: int | None = None
    qdrant_point_count: int | None = None
    graph_node_count: int | None = None
    graph_relationship_count: int | None = None
    # Measured sub-step status/timing; no estimated token/cost data.
    steps: list[StepView] = Field(default_factory=list)
    semantic_progress: dict[str, Any] | None = None


class ChunkView(BaseModel):
    """One indexed chunk as stored in Qdrant (content + provenance)."""

    point_id: str
    chunk_id: str | None = None
    ordinal: int | None = None
    heading_path: list[str] = Field(default_factory=list)
    token_count: int | None = None
    text: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentChunksResponse(BaseModel):
    ingestion_job_id: str
    chunks: list[ChunkView] = Field(default_factory=list)
    # Opaque cursor for the next page (Qdrant scroll offset); null when exhausted.
    next_offset: str | None = None


class GraphRelationshipView(BaseModel):
    type: str
    source: str | None = None
    target: str | None = None
    properties: dict[str, Any] = Field(default_factory=dict)


class DocumentGraphResponse(BaseModel):
    ingestion_job_id: str
    document: dict[str, Any] = Field(default_factory=dict)
    chunks: list[dict[str, Any]] = Field(default_factory=list)
    relationships: list[GraphRelationshipView] = Field(default_factory=list)
