"""Hybrid searcher (step 2): dense + sparse(BM25) within one KB collection.

Qdrant uses one collection per tenant with named vectors
``dense`` + ``bm25`` (server-side IDF), matching what ingestion writes. Scope is
pushed down as a payload filter (tenant_id must; document_id restricted for
doc-level grants). The in-memory searcher is a dense-only fallback for dev/tests.
"""

from __future__ import annotations

import math
from typing import Any

from packages.modules.retrieval.domain.models import ScoredChunk


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (norm_a * norm_b)


def _matches(
    payload: dict,
    tenant_id: str | None,
    document_ids: list[str] | None,
    extra_filters: dict,
) -> bool:
    if tenant_id is not None and payload.get("tenant_id") not in (None, tenant_id):
        return False
    if document_ids is not None and payload.get("document_id") not in document_ids:
        return False
    return all(payload.get(key) == value for key, value in extra_filters.items())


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
        tenant_id: str | None,
        document_ids: list[str] | None,
        extra_filters: dict,
        top_n: int,
        mode: str,
    ) -> list[ScoredChunk]:
        hits = [
            ScoredChunk(id=point_id, score=_cosine(dense_vector, vector), payload=payload)
            for point_id, vector, payload in self._collections.get(collection, [])
            if _matches(payload, tenant_id, document_ids, extra_filters)
        ]
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:top_n]

    async def fetch_texts(
        self,
        *,
        collection: str,
        chunk_ids: list[str],
        allowed_kb_ids: list[str],
    ) -> dict[str, str]:
        result: dict[str, str] = {}
        for _, _, payload in self._collections.get(collection, []):
            cid = payload.get("chunk_id")
            if cid in chunk_ids and payload.get("kb_id") in allowed_kb_ids:
                text = next(
                    (payload[k] for k in ("source_text", "search_text", "text") if payload.get(k)),
                    "",
                )
                if text:
                    result[cid] = text
        return result

    async def fetch_chunks(
        self,
        *,
        collection: str,
        chunk_ids: list[str],
        tenant_id: str,
        document_ids: list[str] | None,
        extra_filters: dict,
    ) -> list[ScoredChunk]:
        wanted = set(chunk_ids)
        return [
            ScoredChunk(id=pid, score=0, payload=dict(payload))
            for pid, _, payload in self._collections.get(collection, [])
            if payload.get("chunk_id") in wanted
            and _matches(payload, tenant_id, document_ids, extra_filters)
        ]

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

    def _build_filter(
        self,
        tenant_id: str | None,
        document_ids: list[str] | None,
        extra_filters: dict,
    ):
        models = self._models
        must = []
        if tenant_id is not None:
            must.append(
                models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id))
            )
        if document_ids is not None:
            must.append(
                models.FieldCondition(
                    key="document_id", match=models.MatchAny(any=list(document_ids))
                )
            )
        for key, value in extra_filters.items():
            must.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
        return models.Filter(must=must) if must else None

    async def search(
        self,
        *,
        collection: str,
        dense_vector: list[float],
        query_text: str,
        tenant_id: str | None,
        document_ids: list[str] | None,
        extra_filters: dict,
        top_n: int,
        mode: str,
    ) -> list[ScoredChunk]:
        # Ingestion creates collections on the first upsert. A fresh installation
        # legitimately has no results; connection/permission errors still propagate.
        if not await self._client.collection_exists(collection_name=collection):
            return []
        models = self._models
        query_filter = self._build_filter(tenant_id, document_ids, extra_filters)
        sparse_query = models.Document(text=query_text, model="qdrant/bm25")

        if mode == "dense":
            response = await self._client.query_points(
                collection_name=collection,
                query=dense_vector,
                using="dense",
                query_filter=query_filter,
                limit=top_n,
                with_payload=True,
            )
        elif mode == "sparse":
            response = await self._client.query_points(
                collection_name=collection,
                query=sparse_query,
                using="bm25",
                query_filter=query_filter,
                limit=top_n,
                with_payload=True,
            )
        else:  # hybrid: fuse dense + bm25 with Reciprocal Rank Fusion
            response = await self._client.query_points(
                collection_name=collection,
                prefetch=[
                    models.Prefetch(
                        query=dense_vector, using="dense", limit=top_n, filter=query_filter
                    ),
                    models.Prefetch(
                        query=sparse_query, using="bm25", limit=top_n, filter=query_filter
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

    async def fetch_texts(
        self,
        *,
        collection: str,
        chunk_ids: list[str],
        allowed_kb_ids: list[str],
    ) -> dict[str, str]:
        """Scroll Qdrant for neighbor text constrained to the effective KB scope."""
        if not chunk_ids or not allowed_kb_ids:
            return {}
        models = self._models
        result: dict[str, str] = {}
        try:
            response = await self._client.scroll(
                collection_name=collection,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(key="chunk_id", match=models.MatchAny(any=chunk_ids)),
                        models.FieldCondition(
                            key="kb_id", match=models.MatchAny(any=allowed_kb_ids)
                        ),
                    ]
                ),
                limit=len(chunk_ids),
                with_payload=True,
                with_vectors=False,
            )
            for point in response[0]:
                payload = dict(point.payload or {})
                cid = payload.get("chunk_id")
                text = next(
                    (payload[k] for k in ("source_text", "search_text", "text") if payload.get(k)),
                    "",
                )
                if cid and text:
                    result[cid] = text
        except Exception:
            pass  # best-effort; don't fail retrieval if neighbor fetch fails
        return result

    async def fetch_chunks(
        self,
        *,
        collection: str,
        chunk_ids: list[str],
        tenant_id: str,
        document_ids: list[str] | None,
        extra_filters: dict,
    ) -> list[ScoredChunk]:
        if not chunk_ids:
            return []
        models = self._models
        query_filter = self._build_filter(tenant_id, document_ids, extra_filters)
        query_filter.must.append(
            models.FieldCondition(
                key="chunk_id",
                match=models.MatchAny(any=list(dict.fromkeys(chunk_ids))),
            )
        )
        points: list[ScoredChunk] = []
        offset = None
        # Paginate to collect all matching chunks within the selected data scope.
        while True:
            page, next_offset = await self._client.scroll(
                collection_name=collection,
                scroll_filter=query_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(
                ScoredChunk(id=str(point.id), score=0, payload=dict(point.payload or {}))
                for point in page
            )
            if len(points) > 5000:
                raise ValueError("Chunk hydration exceeds its point budget")
            if next_offset is None:
                break
            if next_offset == offset:
                raise ValueError("Qdrant scroll did not advance")
            offset = next_offset
        return points

    async def close(self) -> None:
        await self._client.close()
