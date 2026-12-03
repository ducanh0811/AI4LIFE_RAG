from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    tenant_id: str = Field(default="default", min_length=1)
    kb_ids: list[str] = ["default"]
    embedding_url: str = "http://host.docker.internal:18080/v1/embeddings"
    embedding_model: str = "Qwen/Qwen3-VL-Embedding-8B"
    embedding_api_key: str = ""
    embedding_timeout_seconds: float = Field(default=30, gt=0)
    qdrant_url: str = "http://qdrant:6333"
    qdrant_api_key: str | None = None
    neo4j_uri: str = "bolt://neo4j:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"
    rerank_enabled: bool = True
    rerank_url: str = "http://host.docker.internal:18081/v1/rerank"
    rerank_model: str = "Qwen/Qwen3-VL-Reranker-8B"
    rerank_api_key: str = ""
    rerank_timeout_seconds: float = Field(default=60, gt=0)
    document_reorder_enabled: bool = True
    log_level: str = "INFO"
    log_json: bool = False
