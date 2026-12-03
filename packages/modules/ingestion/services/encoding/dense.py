"""Dense-vector encoder interface and model-backed implementation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.integrations.embedding import EmbeddingService


class DenseEncoder(Protocol):
    """Turn ordered search texts into equally ordered dense vectors."""

    def encode_many(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]: ...


class ModelDenseEncoder:
    """Batch search texts through the company OpenAI-compatible embedding service."""

    name = "model-dense-encoder-v1"

    def __init__(self, embedding_service: EmbeddingService) -> None:
        self._embedding_service = embedding_service

    @classmethod
    def from_settings(cls, settings: Settings) -> ModelDenseEncoder:
        return cls(EmbeddingService.from_settings(settings))

    def encode(self, text: str) -> tuple[float, ...]:
        """Encode one text for narrow callers; bundle construction uses batching."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return self.encode_many((text,))[0]

    def encode_many(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("texts must contain only strings")
        vectors = tuple(tuple(vector) for vector in self._embedding_service.get_embeddings(texts))
        if any(not vector for vector in vectors):
            raise ValueError("embedding service returned an empty vector")
        dimensions = {len(vector) for vector in vectors}
        if len(dimensions) > 1:
            raise ValueError("embedding service returned vectors with different dimensions")
        return vectors

    def close(self) -> None:
        self._embedding_service.close()
