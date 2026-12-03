"""Build one canonical document bundle for Qdrant and Neo4j writers."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import NAMESPACE_URL, uuid5

from packages.logging import get_logger
from packages.modules.ingestion.domain.chunking import SectionTree, TextChunk
from packages.modules.ingestion.domain.indexing import IndexedChunk, IndexingBundle
from packages.modules.ingestion.domain.search import SearchDocument
from packages.modules.ingestion.services.encoding import DenseEncoder
from packages.modules.ingestion.services.indexing.embedding_batcher import IndexingEmbeddingBatcher

logger = get_logger(__name__)


class IndexingBundleBuilder:
    """Join enrichment, encoders, and section topology without calling a database."""

    name = "indexing-bundle-v1"

    def __init__(self, *, embedding_batcher: IndexingEmbeddingBatcher | None = None) -> None:
        self._embedding_batcher = embedding_batcher

    def build(
        self,
        *,
        section_tree: SectionTree,
        search_documents: Sequence[SearchDocument],
        dense_encoder: DenseEncoder,
        tenant_id: str = "default",
        kb_id: str = "document_chunks",
    ) -> IndexingBundle:
        content_chunks = section_tree.content_chunks()

        documents_by_id = self._documents_by_id(search_documents)

        chunk_ids = {chunk.id for chunk in content_chunks}
        if chunk_ids != set(documents_by_id):
            raise ValueError("search documents must match SectionTree chunk IDs exactly")

        ordered_chunks = tuple(sorted(content_chunks, key=lambda chunk: chunk.ordinal))

        ordinals = [chunk.ordinal for chunk in ordered_chunks]
        if len(ordinals) != len(set(ordinals)):
            raise ValueError("chunk ordinals must be unique within a document")

        texts = tuple(documents_by_id[chunk.id].search_text for chunk in ordered_chunks)
        dense_vectors = self._encode_many(texts=texts, dense_encoder=dense_encoder)

        if len(dense_vectors) != len(ordered_chunks):
            raise ValueError("dense encoder must return one vector per search document")
        chunks = tuple(
            self._build_chunk(
                chunk=chunk,
                document=documents_by_id[chunk.id],
                previous_chunk=ordered_chunks[index - 1] if index else None,
                next_chunk=ordered_chunks[index + 1] if index + 1 < len(ordered_chunks) else None,
                tenant_id=tenant_id,
                kb_id=kb_id,
                document_id=section_tree.document_id,
                dense_vector=dense_vectors[index],
            )
            for index, chunk in enumerate(ordered_chunks)
        )
        return IndexingBundle(
            document_id=section_tree.document_id,
            strategy=section_tree.strategy,
            chunks=chunks,
            tenant_id=tenant_id,
            kb_id=kb_id,
        )

    def _encode_many(
        self,
        *,
        texts: Sequence[str],
        dense_encoder: DenseEncoder,
    ) -> tuple[tuple[float, ...], ...]:
        if self._embedding_batcher is None:
            logger.warning(
                "indexing.embedding.unbatched_fallback",
                input_count=len(texts),
            )
            return dense_encoder.encode_many(texts)
        return self._embedding_batcher.encode_many(texts=texts, dense_encoder=dense_encoder)

    def _build_chunk(
        self,
        *,
        chunk: TextChunk,
        document: SearchDocument,
        previous_chunk: TextChunk | None,
        next_chunk: TextChunk | None,
        tenant_id: str,
        kb_id: str,
        document_id: str,
        dense_vector: tuple[float, ...],
    ) -> IndexedChunk:
        return IndexedChunk(
            chunk_id=chunk.id,
            qdrant_point_id=self._qdrant_point_id(tenant_id, kb_id, document_id, chunk.id),
            source_text=document.source_text,
            search_text=document.search_text,
            dense_vector=dense_vector,
            sparse_text=document.search_text,
            metadata=document.metadata,
            # Heading hierarchy is metadata in Phase 2.  These chunk-to-chunk
            # fields remain for contract compatibility and later router phases.
            parent_chunk_id=None,
            ancestor_chunk_ids=(),
            child_chunk_ids=(),
            previous_chunk_id=previous_chunk.id if previous_chunk else None,
            next_chunk_id=next_chunk.id if next_chunk else None,
        )

    @staticmethod
    def _documents_by_id(documents: Sequence[SearchDocument]) -> dict[str, SearchDocument]:
        result = {document.id: document for document in documents}
        if len(result) != len(documents):
            raise ValueError("search document IDs must be unique")
        return result

    @staticmethod
    def _qdrant_point_id(
        tenant_id: str,
        kb_id: str,
        document_id: str,
        chunk_id: str,
    ) -> str:
        """Derive a valid, repeatable UUID while retaining the source chunk ID."""
        return str(
            uuid5(
                NAMESPACE_URL,
                f"novodan:{tenant_id}:{kb_id}:{document_id}:{chunk_id}",
            )
        )
