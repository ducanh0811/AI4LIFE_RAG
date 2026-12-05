"""Query embeddings from the same model used during ingestion."""

from __future__ import annotations

import httpx

from packages.embedding_contract import query_input, validate_dimensions


class ProviderEmbedder:
    """OpenAI-compatible embedding service client (POST {url} {model, input})."""

    def __init__(
        self,
        *,
        url: str,
        model: str,
        timeout_seconds: float = 30.0,
        api_key: str = "",
        transport=None,
    ) -> None:
        self._url = url
        self._model = model
        self._client = httpx.Client(
            timeout=timeout_seconds,
            transport=transport,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        response = self._client.post(self._url, json={"model": self._model, "input": texts})
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data", [])
        vectors = [item["embedding"] for item in data]
        try:
            validate_dimensions(self._model, vectors)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed_texts([query_input(self._model, text)])
        if not vectors:
            raise RuntimeError("embedding service returned no vectors")
        return vectors[0]

    def close(self) -> None:
        self._client.close()
