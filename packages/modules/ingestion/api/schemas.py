"""Request/response DTOs for the ingestion API."""

from __future__ import annotations

import hashlib
from typing import Any, Literal
from uuid import uuid4

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from packages.modules.ingestion.domain.knowledge_bases import validate_kb_id, validate_tenant_id
from packages.modules.ingestion.domain.sources import parse_local_uri


class NormalizedSource(BaseModel):
    """Source fields preserved from the document-processing normalized contract."""

    model_config = ConfigDict(extra="allow")

    connector: str | None = None
    file_name: str | None = None
    content_type: str | None = None
    storage_uri: str | None = None
    original_uri: str | None = None
    ingested_at: str | None = None


class DocumentText(BaseModel):
    text: str


class ExtractionMetadata(BaseModel):
    extractor: str
    warnings: list[str] = Field(default_factory=list)


class NormalizedContent(BaseModel):
    text: str
    content_hash: str
    normalization_version: str

    @field_validator("content_hash", mode="before")
    @classmethod
    def normalize_sha256_notation(cls, value: object) -> object:
        """Accept both raw SHA-256 hex and the common ``sha256:<hex>`` URI form."""
        if isinstance(value, str) and value.lower().startswith("sha256:"):
            return value.split(":", maxsplit=1)[1]
        return value


class NormalizedDocumentRequest(BaseModel):
    """Envelope emitted by Normalize and accepted for integration testing."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(min_length=1)
    ingestion_job_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    source: NormalizedSource
    metadata: dict[str, Any] = Field(default_factory=dict)
    content: DocumentText
    lang: str | None = Field(
        default=None,
        validation_alias=AliasChoices("lang", "language"),
    )
    doc_type: str | None = None
    extraction: ExtractionMetadata | None = None
    normalized: NormalizedContent

    @property
    def language(self) -> str | None:
        return self.lang

    @model_validator(mode="after")
    def validate_normalized_hash(self) -> NormalizedDocumentRequest:
        if not self.normalized.text.strip():
            raise ValueError("normalized.text cannot be blank")
        supplied = self.normalized.content_hash
        actual = hashlib.sha256(self.normalized.text.encode("utf-8")).hexdigest()
        if supplied.lower() != actual:
            raise ValueError("normalized.content_hash must be the SHA-256 of normalized.text")
        return self

    @property
    def filename(self) -> str:
        return self.source.file_name or f"{self.document_id}.normalized.json"

    def event_metadata(self) -> dict[str, Any]:
        """Correlation fields retained when publishing document.received."""
        return {
            "source": self.source.connector or "normalized-document",
            "schema_version": self.schema_version,
            "ingestion_job_id": self.ingestion_job_id,
            "tenant_id": self.tenant_id,
            "source_document_id": self.document_id,
            "normalization_version": self.normalized.normalization_version,
            "content_hash": self.normalized.content_hash,
            "language": self.language,
            "doc_type": self.doc_type,
            "document_metadata": self.metadata,
        }


class IngestionBatchRequest(BaseModel):
    """Accept normalized-document object URIs for asynchronous indexing."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(
        min_length=1,
        description="Tenant ID; selects the target Qdrant collection.",
    )
    kb_id: str = Field(
        min_length=1,
        description="Knowledge-base ID stored in point payloads and used for filtering.",
        examples=["hr-policies"],
    )
    source_uris: list[str] = Field(min_length=1, max_length=100)
    batch_id: str | None = Field(default=None, min_length=1)

    @field_validator("tenant_id")
    @classmethod
    def validate_tenant_collection_id(cls, tenant_id: str) -> str:
        return validate_tenant_id(tenant_id)

    @field_validator("kb_id")
    @classmethod
    def validate_knowledge_base_id(cls, kb_id: str) -> str:
        return validate_kb_id(kb_id)

    @field_validator("source_uris")
    @classmethod
    def validate_source_uris(cls, source_uris: list[str]) -> list[str]:
        if len(set(source_uris)) != len(source_uris):
            raise ValueError("source_uris must not contain duplicates")
        for source_uri in source_uris:
            parse_local_uri(source_uri)
        return source_uris

    def resolved_batch_id(self) -> str:
        return self.batch_id or f"batch-{uuid4()}"


class IngestionJobAcceptedResponse(BaseModel):
    ingestion_job_id: str
    event_id: str
    source_uri: str
    sequence: int
    status: str = "queued"


class IngestionJobRetryAcceptedResponse(BaseModel):
    ingestion_job_id: str
    event_id: str
    source_uri: str
    sequence: int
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
    kb_id: str
    source_uri: str
    state: Literal["pending", "processing", "completed", "failed"]
    document_id: str | None = None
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


class IngestionBatchAcceptedResponse(BaseModel):
    batch_id: str
    tenant_id: str
    kb_id: str
    status: str = "queued"
    dispatch_strategy: str
    jobs: list[IngestionJobAcceptedResponse]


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
    document_id: str | None = None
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
