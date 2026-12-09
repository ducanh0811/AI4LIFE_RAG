from pydantic import Field

from packages.modules.retrieval.core.config import Settings as RetrievalSettings


class Settings(RetrievalSettings):
    llm_base_url: str = "http://host.docker.internal:9080/v1"
    llm_model: str = ""
    llm_api_key: str = ""
    llm_timeout_seconds: float = Field(default=90, gt=0)
    llm_max_tokens: int = Field(default=4096, ge=1, le=32000)
    llm_disable_thinking: bool = False
    chat_context_chars: int = Field(default=24000, ge=100, le=200000)
