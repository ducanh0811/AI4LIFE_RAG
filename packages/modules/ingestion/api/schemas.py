"""Minimal single-file ingestion contracts."""

from hashlib import sha256
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from packages.modules.ingestion.domain.prepared import PreparedChunk
from packages.modules.ingestion.domain.sources import parse_local_uri


class NormalizedDocumentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    format: Literal["prepared-chunks-v1"] | None = None
    prepared_chunks: list[PreparedChunk] | None = Field(default=None, min_length=1)
    source_hash: str | None = None
    original_source_uri: str | None = None
    preparation: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_prepared(self):
        if self.prepared_chunks is None:
            if self.format is not None or self.source_hash or self.original_source_uri or self.preparation:
                raise ValueError("prepared-chunks-v1 requires prepared_chunks")
            return self
        if self.format != "prepared-chunks-v1":
            raise ValueError("prepared_chunks requires format prepared-chunks-v1")
        if self.source_hash != sha256(self.text.encode("utf-8")).hexdigest():
            raise ValueError("Prepared source checksum mismatch")
        if self.original_source_uri:
            parse_local_uri(self.original_source_uri)
        previous = -1
        for chunk in self.prepared_chunks:
            if not 0 <= chunk.start_offset < chunk.end_offset <= len(self.text):
                raise ValueError("Prepared chunk offsets are outside the source")
            order_offset = chunk.start_offset
            if chunk.provenance.get("horizontal_table_projection"):
                spans = chunk.provenance.get("source_spans")
                if (not isinstance(spans, list) or not spans
                        or any(not isinstance(span, dict) or type(span.get("start")) is not int
                               or type(span.get("end")) is not int
                               or not 0 <= span["start"] < span["end"] <= len(self.text)
                               for span in spans)):
                    raise ValueError("Invalid projected table source spans")
                order_offset = min(span["start"] for span in spans)
            if order_offset < previous:
                raise ValueError("Prepared chunks must be in source order")
            previous = order_offset
            section = chunk.metadata.get("semantic_section") or {}
            if not isinstance(section, dict):
                raise ValueError("Invalid section metadata")
            if section.get("metadata_status") == "pending":
                raise ValueError("Prepared enrichment is unfinished")
            if chunk.content_type == "prose" and self.text[chunk.start_offset:chunk.end_offset] != chunk.text:
                raise ValueError("Prepared prose differs from its original source span")
        return self

    @field_validator("text")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("text cannot be blank")
        return value


class IngestionJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_uri: str = Field(min_length=1)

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
