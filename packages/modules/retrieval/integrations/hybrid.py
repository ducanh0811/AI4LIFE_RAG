"""Dense + BM25 search over the current file collection, fused with RRF."""

from __future__ import annotations

import math
from typing import Any

from packages.modules.retrieval.domain.models import ScoredChunk


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (norm_a * norm_b)


class InMemoryHybridSearcher:
    """Dense-only cosine over an in-process store grouped by collection."""

    def __init__(self) -> None:
        self._collections: dict[str, list[tuple[str, list[float], dict]]] = {}

    def add(self, *, collection: str, point_id: str, vector: list[float], payload: dict) -> None:
        self._collections.setdefault(collection, []).append((point_id, vector, payload))

    async def search(
        self,
        *,
        collection: str,
        dense_vector: list[float],
        query_text: str,
        top_n: int,
        mode: str,
    ) -> list[ScoredChunk]:
        hits = [
            ScoredChunk(id=point_id, score=_cosine(dense_vector, vector), payload=payload)
            for point_id, vector, payload in self._collections.get(collection, [])
        ]
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:top_n]

    async def ping(self) -> None:
        return None


class QdrantHybridSearcher:
    """Real Qdrant dense + BM25 fusion (RRF)."""

    def __init__(self, *, url: str, api_key: str | None = None) -> None:
        try:
            from qdrant_client import AsyncQdrantClient, models
        except ImportError as exc:  # pragma: no cover - requires the ml extra
            raise RuntimeError('Qdrant hybrid requires the "ml" extra (qdrant-client)') from exc
        self._models = models
        self._client: Any = AsyncQdrantClient(url=url, api_key=api_key)

    async def search(
        self,
        *,
        collection: str,
        dense_vector: list[float],
        query_text: str,
        top_n: int,
        mode: str,
    ) -> list[ScoredChunk]:
        # Ingestion creates collections on the first upsert. A fresh installation
        # legitimately has no results; connection/permission errors still propagate.
        if not await self._client.collection_exists(collection_name=collection):
            return []
        models = self._models
        sparse_query = models.Document(text=query_text, model="qdrant/bm25")

        if mode == "dense":
            response = await self._client.query_points(
                collection_name=collection,
                query=dense_vector,
                using="dense",
                limit=top_n,
                with_payload=True,
            )
        elif mode == "sparse":
            response = await self._client.query_points(
                collection_name=collection,
                query=sparse_query,
                using="bm25",
                limit=top_n,
                with_payload=True,
            )
        else:  # hybrid: fuse dense + bm25 with Reciprocal Rank Fusion
            response = await self._client.query_points(
                collection_name=collection,
                prefetch=[
                    models.Prefetch(
                        query=dense_vector, using="dense", limit=top_n
                    ),
                    models.Prefetch(
                        query=sparse_query, using="bm25", limit=top_n
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_n,
                with_payload=True,
            )
        return [
            ScoredChunk(
                id=str(point.id),
                score=float(point.score),
                payload=dict(point.payload or {}),
            )
            for point in response.points
        ]

    async def ping(self) -> None:
        await self._client.get_collections()

    async def close(self) -> None:
        await self._client.close()
