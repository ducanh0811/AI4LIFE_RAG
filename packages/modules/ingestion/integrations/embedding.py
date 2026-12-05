"""OpenAI-compatible embedding client used by the ingestion worker."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx

from packages.embedding_contract import validate_dimensions
from packages.modules.ingestion.core.config import Settings


class EmbeddingService:
    """Request one dense vector per input text from the configured model."""

    def __init__(
        self,
        *,
        url: str,
        model: str,
        timeout_seconds: float = 30.0,
        api_key: str = "",
        client: httpx.Client | None = None,
    ) -> None:
        self._url = url
        self._model = model
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # The endpoint is usually a localhost/company port-forward. It must not
        # be sent through ambient HTTP proxy variables.
        self._client = client or httpx.Client(timeout=timeout_seconds, trust_env=False)
        self._owns_client = client is None

    @classmethod
    def from_settings(cls, settings: Settings) -> EmbeddingService:
        if not settings.embedding_url or not settings.embedding_model:
            raise ValueError("EMBEDDING_URL and EMBEDDING_MODEL must both be configured")
        return cls(
            url=settings.embedding_url,
            model=settings.embedding_model,
            timeout_seconds=settings.embedding_timeout_seconds,
            api_key=settings.embedding_api_key,
        )

    def get_embeddings(self, texts: Sequence[str]) -> list[list[float]]:
        """Return vectors in the endpoint's ``data`` order.

        The endpoint follows the OpenAI embeddings response shape:
        ``{\"data\": [{\"embedding\": [...]}, ...]}``.
        """
        if not texts:
            return []

        response = self._client.post(
            self._url,
            json={"model": self._model, "input": list(texts)},
            headers=self._headers,
        )
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
        data = payload.get("data")
        if not isinstance(data, list):
            raise ValueError("Embedding response must contain a list at 'data'")

        vectors: list[list[float]] = []
        for index, item in enumerate(data):
            vector = item.get("embedding") if isinstance(item, dict) else None
            is_numeric_vector = isinstance(vector, list) and all(
                isinstance(value, (int, float)) for value in vector
            )
            if not is_numeric_vector:
                raise ValueError(f"Embedding response item {index} has no numeric 'embedding' list")
            vectors.append([float(value) for value in vector])

        if len(vectors) != len(texts):
            raise ValueError("Embedding response count does not match input count")
        validate_dimensions(self._model, vectors)
        return vectors

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
