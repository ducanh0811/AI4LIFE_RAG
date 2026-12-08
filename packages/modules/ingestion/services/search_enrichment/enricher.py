"""Pseudo search enrichment, deliberately independent of vector databases."""

from __future__ import annotations

from packages.modules.ingestion.domain.chunking import SectionNode, SectionTree, TextChunk
from packages.modules.ingestion.domain.search import SearchDocument


class SearchEnricher:
    """Flatten a Section Tree into documents suitable for later indexing.

    This component intentionally does not create dense vectors, tokenize BM25,
    or call Qdrant/Neo4j. A worker can use its deterministic output as the
    shared input to those infrastructure-specific adapters.
    """

    name = "search-enrichment-v1"

    def enrich(
        self, tree: SectionTree, *, source_snapshot: str | None = None
    ) -> tuple[SearchDocument, ...]:
        """Produce depth-first documents with body, hierarchy context, and metadata."""
        return tuple(
            self._to_search_document(section, chunk, tree, source_snapshot=source_snapshot)
            for section, chunk in tree.iter_content_items()
        )

    def _to_search_document(
        self, section: SectionNode, chunk: TextChunk, tree: SectionTree, *, source_snapshot=None
    ) -> SearchDocument:
        source_text = chunk.text
        path_text = " > ".join(section.heading_path)
        # Context is separate from source text so protected chunks retain their
        # source offsets and provenance while embeddings keep useful framing.
        enrichment = chunk.metadata.get("enrichment") or {}
        parts = [path_text, chunk.context_prefix]
        if enrichment.get("summary") and enrichment.get("keywords"):
            parts.extend(["Tóm tắt: " + enrichment["summary"],
                          "Từ khóa: " + ", ".join(enrichment["keywords"])])
        search_text = "\n\n".join([*dict.fromkeys(part for part in parts if part), source_text])
        metadata = {
            **chunk.metadata,
            "section_id": section.id,
            "chunk_id": chunk.id,
            "ordinal": chunk.ordinal,
            "title": enrichment.get("title") or section.title,
            "heading_path": list(section.heading_path),
            "parent_section_id": chunk.parent_section_id,
            "parent_section_parent_id": section.parent_id,
            "level": section.level,
            "has_child_sections": bool(section.children),
            "start_offset": chunk.start_offset,
            "end_offset": chunk.end_offset,
            "content_type": chunk.content_type,
            "token_count": chunk.token_count,
            "language": chunk.language,
            "context_prefix": chunk.context_prefix,
            "provenance": chunk.provenance,
            "chunking_strategy": chunk.strategy,
            "enrichment_strategy": self.name,
            "section_tree_strategy": tree.strategy,
        }
        if source_snapshot is not None:
            metadata["source_span_text"] = source_snapshot[chunk.start_offset : chunk.end_offset]
        return SearchDocument(
            id=chunk.id,
            source_text=source_text,
            search_text=search_text,
            metadata=metadata,
        )
