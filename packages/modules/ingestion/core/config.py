"""Application settings, loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from packages.embedding_contract import HARRIER_MODEL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # Runtime configuration belongs beside this service. Docker Compose
        # injects the same file into both the API and worker containers.
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    log_level: str = "INFO"
    log_json: bool = False

    # Shared filesystem directory for normalized JSON (same API/worker mount).
    data_dir: Path = Path("./data")
    artifacts_dir: Path = Path("./artifacts/ingestion")

    ingestion_llm_base_url: str | None = None
    ingestion_llm_model: str | None = None
    ingestion_llm_api_key: str | None = None
    ingestion_llm_timeout_seconds: float | None = Field(default=None, gt=0)
    ingestion_llm_max_tokens: int | None = Field(default=None, ge=1, le=32000)
    book_enrichment_enabled: bool = True

    def json_llm_config(self, defaults):
        from packages.llm_json import JsonLLMConfig

        return JsonLLMConfig(
            self.ingestion_llm_base_url or defaults.llm_base_url,
            self.ingestion_llm_api_key or defaults.llm_api_key,
            self.ingestion_llm_model or defaults.llm_model,
            self.ingestion_llm_timeout_seconds or defaults.llm_timeout_seconds,
            self.ingestion_llm_max_tokens or defaults.llm_max_tokens,
        )

    # Celery/Redis runs asynchronous ingestion; it is not a chat cache.
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_max_retries: int = 3
    celery_retry_backoff_seconds: float = 1.0
    celery_redis_visibility_timeout_seconds: int = 3600

    # Indexing saga checkpoints live in Redis (reuses the Celery broker by
    # default, so there is no separate datastore). A successful operation drops
    # its checkpoint; a failed one is kept with a TTL so a Celery retry resumes
    # at the failed step. A short "completed" tombstone keeps status polling and
    # duplicate-delivery dedup working right after success.
    operation_store_redis_url: str | None = None
    operation_checkpoint_ttl_seconds: int = 604800  # 7d: in-flight / failed
    operation_completed_ttl_seconds: int = 3600  # success tombstone; 0 = delete now
    # Single-owner processing lease. A claim marks the operation "processing" and
    # holds a lease for this long; a competing (duplicate) delivery is refused
    # while the lease is live, and only a redelivery after a crash (lease expired)
    # may re-claim. Keep <= the Celery visibility timeout.
    operation_lease_ttl_seconds: int = 3600

    @property
    def resolved_operation_store_redis_url(self) -> str:
        return self.operation_store_redis_url or self.celery_broker_url

    # Embedding service (company-forwarded in local development).
    embedding_url: str | None = None
    embedding_model: str | None = HARRIER_MODEL
    embedding_api_key: str = ""
    embedding_timeout_seconds: float = 30.0

    # The chunking token counter uses the embedding model's tokenizer, but not
    # its weights. Production images pre-cache the tokenizer at build time
    # and keep this local-only to avoid a runtime Hugging Face dependency.
    tokenizer_model: str = HARRIER_MODEL
    tokenizer_local_files_only: bool = True

    # Final embedding requests sent before Qdrant indexing.  These limits are
    # deliberately separate from CHUNK_SEMANTIC_* paragraph embedding limits.
    indexing_embedding_batch_size: int = 10
    indexing_embedding_max_payload_tokens: int = 4000
    indexing_embedding_max_input_tokens: int = 1200

    # Markdown chunking. These limits deliberately live at one configuration
    # boundary so routing policies can be tuned without changing code.
    chunk_target_tokens: int = 500
    chunk_soft_max_tokens: int = 700
    chunk_hard_max_tokens: int = 900
    chunk_min_tokens: int = 100
    chunk_semantic_enabled: bool = True
    chunk_semantic_min_tokens: int = 1200
    chunk_semantic_min_paragraphs: int = 5
    chunk_semantic_distance_percentile: float = 85.0
    chunk_max_tiny_ratio: float = 0.4
    chunk_context_prefix_max_tokens: int = 80
    chunk_semantic_batch_size: int = 32
    chunk_semantic_max_payload_tokens: int = 8000

    @model_validator(mode="after")
    def _validate_chunking_limits(self) -> Settings:
        if not 1 <= self.chunk_min_tokens <= self.chunk_target_tokens:
            raise ValueError("CHUNK_MIN_TOKENS must be between 1 and CHUNK_TARGET_TOKENS")
        if not self.chunk_target_tokens <= self.chunk_soft_max_tokens <= self.chunk_hard_max_tokens:
            raise ValueError(
                "chunk token limits must satisfy target <= soft maximum <= hard maximum"
            )
        if self.chunk_semantic_min_tokens < self.chunk_target_tokens:
            raise ValueError("CHUNK_SEMANTIC_MIN_TOKENS must be at least CHUNK_TARGET_TOKENS")
        if self.chunk_semantic_min_paragraphs < 1:
            raise ValueError("CHUNK_SEMANTIC_MIN_PARAGRAPHS must be positive")
        if not 0 < self.chunk_semantic_distance_percentile <= 100:
            raise ValueError("CHUNK_SEMANTIC_DISTANCE_PERCENTILE must be in (0, 100]")
        if not 0 <= self.chunk_max_tiny_ratio <= 1:
            raise ValueError("CHUNK_MAX_TINY_RATIO must be between 0 and 1")
        if self.chunk_context_prefix_max_tokens < 0:
            raise ValueError("CHUNK_CONTEXT_PREFIX_MAX_TOKENS must not be negative")
        if self.chunk_semantic_batch_size < 1 or self.chunk_semantic_max_payload_tokens < 1:
            raise ValueError("semantic batch and payload limits must be positive")
        if self.celery_redis_visibility_timeout_seconds < 1:
            raise ValueError("CELERY_REDIS_VISIBILITY_TIMEOUT_SECONDS must be positive")
        if self.operation_checkpoint_ttl_seconds < 1:
            raise ValueError("OPERATION_CHECKPOINT_TTL_SECONDS must be positive")
        if self.operation_completed_ttl_seconds < 0:
            raise ValueError("OPERATION_COMPLETED_TTL_SECONDS must not be negative")
        if self.operation_lease_ttl_seconds < 1:
            raise ValueError("OPERATION_LEASE_TTL_SECONDS must be positive")
        if not self.tokenizer_model.strip():
            raise ValueError("TOKENIZER_MODEL must not be empty")
        if self.indexing_embedding_batch_size < 1:
            raise ValueError("INDEXING_EMBEDDING_BATCH_SIZE must be positive")
        if self.indexing_embedding_max_payload_tokens < 1:
            raise ValueError("INDEXING_EMBEDDING_MAX_PAYLOAD_TOKENS must be positive")
        if self.indexing_embedding_max_input_tokens < 1:
            raise ValueError("INDEXING_EMBEDDING_MAX_INPUT_TOKENS must be positive")
        if self.indexing_embedding_max_input_tokens > self.indexing_embedding_max_payload_tokens:
            raise ValueError(
                "INDEXING_EMBEDDING_MAX_INPUT_TOKENS must not exceed "
                "INDEXING_EMBEDDING_MAX_PAYLOAD_TOKENS"
            )
        return self

    # Neo4j (company-forwarded over Bolt during local development).
    neo4j_host: str = "localhost"
    neo4j_bolt_port: int = 7687
    neo4j_user: str | None = None
    neo4j_password: str | None = None
    neo4j_database: str = "neo4j"

    @property
    def neo4j_uri(self) -> str:
        return f"bolt://{self.neo4j_host}:{self.neo4j_bolt_port}"

    # Qdrant (company-forwarded over HTTP during local development).
    qdrant_host: str = "localhost"
    qdrant_http_port: int = 6333
    qdrant_grpc_port: int = 6334
    qdrant_api_key: str | None = None
    qdrant_collection_name: str = "document_chunks"
    qdrant_batch_size: int = 100
    qdrant_timeout_seconds: float = 10.0

    @field_validator("qdrant_api_key", mode="before")
    @classmethod
    def _blank_qdrant_api_key_is_none(cls, value: object) -> object:
        """Treat an empty/whitespace QDRANT_API_KEY as absent.

        qdrant-client switches to HTTPS as soon as a non-None api_key is supplied,
        so a blank env var (common when the key is declared but unused for an
        unsecured local Qdrant) would make the client speak TLS to the plain-HTTP
        port and fail with `SSL: WRONG_VERSION_NUMBER`.
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
