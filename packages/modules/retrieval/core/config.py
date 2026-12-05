from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from packages.embedding_contract import HARRIER_MODEL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    qdrant_collection_name: str = Field(default="document_chunks", min_length=1)
    embedding_url: str = "http://host.docker.internal:18080/v1/embeddings"
    embedding_model: str = HARRIER_MODEL
    embedding_api_key: str = ""
    embedding_timeout_seconds: float = Field(default=30, gt=0)
    qdrant_url: str = "http://qdrant:6333"
    qdrant_api_key: str | None = None
    neo4j_uri: str = "bolt://neo4j:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"
    document_reorder_enabled: bool = True
    log_level: str = "INFO"
    log_json: bool = False
