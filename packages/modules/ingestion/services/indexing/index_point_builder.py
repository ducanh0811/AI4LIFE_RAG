"""Project an infrastructure-neutral indexing bundle to Qdrant point payloads."""

from __future__ import annotations

from dataclasses import dataclass

from packages.modules.ingestion.domain.indexing import IndexedChunk, IndexingBundle


@dataclass(frozen=True)
class IndexPoint:
    """A JSON-safe Qdrant point with named dense and sparse vectors."""

    id: str
    dense_vector: tuple[float, ...]
    sparse_text: str
    payload: dict[str, object]

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "vector": {
                "dense": list(self.dense_vector),
                "bm25": {"text": self.sparse_text, "model": "qdrant/bm25"},
            },
            "payload": self.payload,
        }


class IndexPointBuilder:
    """Make Qdrant points without importing or calling the Qdrant client."""

    name = "qdrant-index-point-v1"

    def build(self, bundle: IndexingBundle) -> tuple[IndexPoint, ...]:
        return tuple(self._build_point(bundle, chunk) for chunk in bundle.chunks)

    def _build_point(self, bundle: IndexingBundle, chunk: IndexedChunk) -> IndexPoint:
        if not chunk.dense_vector:
            raise ValueError("Qdrant dense vector must not be empty")
        payload = {
            "ordinal": chunk.metadata.get("ordinal"),
            "heading_path": chunk.metadata.get("heading_path", []),
            "source_uri": chunk.metadata.get("source_uri"),
            "ingestion_job_id": chunk.metadata.get("ingestion_job_id"),
            "chunk_id": chunk.chunk_id,
            "token_count": chunk.metadata.get("token_count"),
            "source_text": chunk.source_text,
            "search_text": chunk.search_text,
            **{
                key: chunk.metadata.get(key)
                for key in (
                    "chunking_strategy",
                    "start_offset",
                    "end_offset",
                    "content_type",
                    "provenance",
                    "context_prefix",
                    "source_span_text",
                )
            },
            **{
                key: chunk.metadata[key]
                for key in (
                    "source_hash",
                    "processing_profile",
                    "semantic_section_id",
                    "semantic_section",
                    "unit_ids",
                    "sentence_ids",
                    "pages",
                    "enrichment",
                    "title",
                    "summary",
                    "keywords",
                    "source_token_count",
                    "search_token_count",
                    "enrichment_strategy",
                )
                if key in chunk.metadata
            },
            "previous_chunk_id": chunk.previous_chunk_id,
            "next_chunk_id": chunk.next_chunk_id,
        }
        return IndexPoint(
            id=chunk.qdrant_point_id,
            dense_vector=chunk.dense_vector,
            sparse_text=chunk.sparse_text,
            payload=payload,
        )
