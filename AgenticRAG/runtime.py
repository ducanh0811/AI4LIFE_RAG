"""Configuration and composition for the web chat."""

from __future__ import annotations

from contextlib import AsyncExitStack
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from packages.modules.retrieval.integrations.embedder import ProviderEmbedder
from packages.modules.retrieval.integrations.hybrid import QdrantHybridSearcher
from packages.modules.retrieval.integrations.rerank import IdentityReranker
from packages.modules.retrieval.services.pipeline import RetrievalPipeline

from .adapters import DEFAULT_BASE_URL, DEFAULT_MODEL, LinkedChunks, OpenRouter
from .core import AgenticRAG


class Settings(BaseSettings):
    # Đọc .env gốc rồi áp dụng cấu hình riêng của AgenticRAG và biến shell.
    model_config = SettingsConfigDict(
        env_file=(Path(".env"), Path(__file__).with_name(".env")),
        env_file_encoding="utf-8", extra="ignore"
    )
    openrouter_api_key: str = ""
    openrouter_base_url: str = DEFAULT_BASE_URL
    openrouter_model: str = DEFAULT_MODEL
    openrouter_reasoning: Literal["off", "on", "provider_default"] = "off"
    openrouter_json_mode: bool = True
    openrouter_max_tokens: int = Field(default=512, ge=1)
    openrouter_timeout_seconds: float = Field(default=60, gt=0)
    embedding_model: str = "microsoft/harrier-oss-v1-0.6b"
    embedding_url: str = "http://127.0.0.1:18080/v1/embeddings"
    embedding_api_key: str = ""
    embedding_query_instruction: str = "Retrieve passages that answer the technical question."
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: str | None = None
    qdrant_collection_name: str = "document_chunks"
    rag_top_n: int = Field(default=20, ge=1, le=500)
    rag_top_k: int = Field(default=6, ge=1, le=50)
    rag_context_chars: int = Field(default=24000, ge=300)

    @model_validator(mode="after")
    def validate_limits(self):
        if self.rag_top_k > self.rag_top_n:
            raise ValueError("RAG_TOP_K cannot exceed RAG_TOP_N")
        return self


def create_model(settings: Settings, stack: AsyncExitStack, model_id: str) -> OpenRouter:
    llm = OpenRouter(
        api_key=settings.openrouter_api_key, model=model_id,
        base_url=settings.openrouter_base_url,
        reasoning={"off": False, "on": True, "provider_default": None}[
            settings.openrouter_reasoning
        ],
        json_mode=settings.openrouter_json_mode,
        max_tokens=settings.openrouter_max_tokens, timeout=settings.openrouter_timeout_seconds,
    )
    stack.push_async_callback(llm.close)
    return llm


def create_core(
    settings: Settings, stack: AsyncExitStack, llm: OpenRouter, *, agent_enabled: bool = True
) -> AgenticRAG:
    embedder = ProviderEmbedder(
        url=settings.embedding_url, model=settings.embedding_model,
        api_key=settings.embedding_api_key,
        query_instruction=settings.embedding_query_instruction,
    )
    stack.callback(embedder.close)
    searcher = QdrantHybridSearcher(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    stack.push_async_callback(searcher.close)
    collection = settings.qdrant_collection_name
    # IdentityReranker giữ thứ hạng RRF và cắt top K, không gọi model rerank.
    retrieval = RetrievalPipeline(
        embedder=embedder, searcher=searcher, reranker=IdentityReranker(),
        collection_name=collection, reorder=False,
    )
    linked = LinkedChunks(searcher=searcher, collection=collection)

    # Câu hỏi gốc và query viết lại dùng chung retriever và collection.
    async def search(query):
        return await retrieval.retrieve(
            message=query, top_k=settings.rag_top_k, top_n=settings.rag_top_n, mode="hybrid"
        )

    return AgenticRAG(
        search=search, expand=linked.expand, complete=llm.complete,
        context_chars=settings.rag_context_chars, agent_enabled=agent_enabled,
    )
