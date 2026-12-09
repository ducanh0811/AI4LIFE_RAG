"""Async Qdrant reader for inspection endpoints (chunk content + provenance).

Separate from the write adapter (``QdrantVectorAdapter``, sync, used by the Celery
worker). The API process reads chunk payloads for one document so the
frontend can show real chunk content and its Qdrant point provenance.
"""

from __future__ import annotations

from typing import Any

from packages.modules.ingestion.core.config import Settings

# Payload keys that carry the chunk text; kept out of the flattened metadata view.
_TEXT_KEYS = ("source_text", "search_text", "text")


class QdrantChunkReader:
    def __init__(self, *, url: str, api_key: str | None = None, timeout: float = 10.0) -> None:
        from qdrant_client import AsyncQdrantClient, models

        self._models = models
        self._client: Any = AsyncQdrantClient(
            url=url, api_key=api_key, timeout=timeout, check_compatibility=False
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> QdrantChunkReader:
        url = f"http://{settings.qdrant_host}:{settings.qdrant_http_port}"
        return cls(
            url=url,
            api_key=settings.qdrant_api_key,
            timeout=settings.qdrant_timeout_seconds,
        )

    async def scroll_document_chunks(
        self,
        *,
        collection: str,
        ingestion_job_id: str,
        limit: int,
        offset: str | None = None,
    ) -> tuple[list[dict], str | None]:
        """Return (chunks, next_offset) for one document, paginated."""
        models = self._models
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="ingestion_job_id", match=models.MatchValue(value=ingestion_job_id)
                ),
            ]
        )
        points, next_offset = await self._client.scroll(
            collection_name=collection,
            scroll_filter=query_filter,
            limit=limit,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        chunks = [self._to_chunk(point) for point in points]
        return chunks, (str(next_offset) if next_offset is not None else None)

    @staticmethod
    def _to_chunk(point: Any) -> dict:
        payload = dict(point.payload or {})
        text = next((payload[key] for key in _TEXT_KEYS if payload.get(key)), "")
        metadata = {k: v for k, v in payload.items() if k not in _TEXT_KEYS}
        return {
            "point_id": str(point.id),
            "chunk_id": payload.get("chunk_id"),
            "ordinal": payload.get("ordinal"),
            "heading_path": payload.get("heading_path") or [],
            "token_count": payload.get("token_count"),
            "text": text,
            "metadata": metadata,
        }

    async def close(self) -> None:
        await self._client.close()

    async def by_ids(self, chunk_ids):
        if not chunk_ids:
            return {}
        from packages.modules.ingestion.services.indexing.bundle_builder import (
            IndexingBundleBuilder,
        )

        points = await self._client.retrieve(
            collection_name=self.collection_name,
            ids=[IndexingBundleBuilder._qdrant_point_id(item) for item in chunk_ids],
            with_payload=True,
            with_vectors=False,
        )
        return {
            point.payload["chunk_id"]: dict(point.payload)
            for point in points
            if point.payload and point.payload.get("chunk_id")
        }

    async def by_ordinal_range(
        self,
        *,
        ingestion_job_id: str,
        min_ordinal: int,
        max_ordinal: int,
    ) -> list[dict]:
        """Fetch raw chunk payloads in [min_ordinal, max_ordinal] in one Qdrant query."""
        if min_ordinal > max_ordinal:
            return []
        models = self._models
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="ingestion_job_id",
                    match=models.MatchValue(value=ingestion_job_id),
                ),
                models.FieldCondition(
                    key="ordinal",
                    range=models.Range(gte=min_ordinal, lte=max_ordinal),
                ),
            ]
        )
        limit = max(1, (max_ordinal - min_ordinal + 1) * 2)
        points, _ = await self._client.scroll(
            collection_name=self.collection_name,
            scroll_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        payloads = [dict(point.payload) for point in points if point.payload]
        payloads.sort(
            key=lambda item: (
                item.get("ordinal") if isinstance(item.get("ordinal"), int) else float("inf"),
                str(item.get("chunk_id") or ""),
            )
        )
        return payloads
