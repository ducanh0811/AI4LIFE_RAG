"""Load exact chunk boundaries from a prepared file, without calling a model."""

from hashlib import sha256

from packages.modules.ingestion.domain.chunking import (
    ChunkingResult,
    SectionNode,
    SectionTree,
    TextChunk,
    deterministic_chunk_id,
)


def load_prepared_chunks(document, normalized):
    sections = {}
    for ordinal, item in enumerate(document.prepared_chunks):
        path = tuple(item.heading_path)
        section_id = sha256(repr(path).encode()).hexdigest()
        if path not in sections:
            sections[path] = SectionNode(id=section_id, title=path[-1] if path else None,
                level=max(1, len(path)), heading_path=path, parent_id=None)
        metadata = {**item.metadata, **normalized.metadata,
            "title": item.title, "summary": item.summary, "keywords": item.keywords,
            "enrichment": {**(item.metadata.get("enrichment") or {}),
                           "title": item.title, "summary": item.summary, "keywords": item.keywords},
            "section_id": section_id}
        sections[path].content_chunks.append(TextChunk(
            id=deterministic_chunk_id(document_id=normalized.document_id, ordinal=ordinal, text=item.text),
            ordinal=ordinal, text=item.text, start_offset=item.start_offset, end_offset=item.end_offset,
            heading_path=path, strategy="prepared-chunks-v1", metadata=metadata,
            content_type=item.content_type, token_count=item.token_count,
            context_prefix=item.context_prefix, provenance=item.provenance, parent_section_id=section_id,
        ))
    tree = SectionTree(strategy="prepared-chunks-v1", roots=list(sections.values()))
    return ChunkingResult(chunks=tree.content_chunks(), section_tree=tree)
