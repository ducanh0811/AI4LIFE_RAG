"""Reconstruct LLM-selected sections from source, then fit indexable chunks."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

from packages.modules.ingestion.core.config import Settings, get_settings
from packages.modules.ingestion.domain.chunking import (
    ChunkContentType,
    ChunkingResult,
    MarkdownBlock,
    NormalizedText,
    TextChunk,
    deterministic_chunk_id,
)
from packages.modules.ingestion.domain.semantic import BookSourceMap, ProtectedPiece
from packages.modules.ingestion.services.chunking.book_source import (
    BookSourceParser,
    book_heading_levels,
)
from packages.modules.ingestion.services.chunking.llm_sectioner import LLMSectioner, SemanticSection
from packages.modules.ingestion.services.chunking.markdown_structure_chunker import (
    MarkdownStructureChunker,
)
from packages.modules.ingestion.services.chunking.section_tree import SectionTreeBuilder
from packages.modules.ingestion.services.chunking.token_counter import (
    RegexTokenCounter,
    TokenCounter,
)


class BookSemanticChunker:
    name = "industrial-network-sentence-llm-v1"

    def __init__(
        self, *, sectioner: LLMSectioner, settings: Settings | None = None,
        token_counter: TokenCounter | None = None,
    ):
        self.sectioner = sectioner
        self.settings = settings or get_settings()
        self.counter = token_counter or RegexTokenCounter()
        self.parser = BookSourceParser()
        self.source_map: BookSourceMap | None = None
        self.sections: tuple[SemanticSection, ...] = ()
        self.protected = MarkdownStructureChunker(settings=self.settings, token_counter=self.counter)
        self.tree_builder = SectionTreeBuilder(heading_resolver=book_heading_levels)

    async def chunk(self, document: NormalizedText) -> ChunkingResult:
        source = self.parser.parse(document)
        self.source_map = source
        self.sections = await self.sectioner.section(source)
        self._validate_coverage(source)
        chunks = []
        for section in self.sections:
            units = source.units[section.start_unit - 1:section.end_unit]
            pending = []
            for unit in units:
                if unit.kind != "prose":
                    if pending:
                        chunks.append(self._chunk(document, source, section, pending, len(chunks)))
                        pending = []
                    count = self.counter.count(unit.text)
                    if unit.kind in {"math", "figure"} and count > self.settings.chunk_hard_max_tokens:
                        raise ValueError(f"Protected {unit.kind} exceeds source budget at {unit.start_offset}")
                    content_type = (
                        unit.kind if unit.kind in {"table", "code", "list"} else "other"
                    )
                    block = MarkdownBlock(
                        content_type=ChunkContentType(content_type), text=unit.text,
                        start_offset=unit.start_offset, end_offset=unit.end_offset,
                        section_id=None, section_path=unit.heading_path, token_count=count,
                        provenance={"source_start": unit.start_offset, "source_end": unit.end_offset},
                    )
                    for piece in self.protected.split_protected(block):
                        chunk = self._chunk(document, source, section, [unit], len(chunks), piece=piece)
                        chunks.append(replace(chunk, content_type=content_type))
                    continue
                if self.counter.count(unit.text) > self.settings.chunk_hard_max_tokens:
                    raise ValueError(
                        f"Oversized sentence {unit.sentence_id} at source "
                        f"[{unit.start_offset},{unit.end_offset}) exceeds "
                        f"{self.settings.chunk_hard_max_tokens} tokens"
                    )
                if pending:
                    count = self.counter.count(document.text[pending[0].start_offset:unit.end_offset])
                    current = self.counter.count(document.text[
                        pending[0].start_offset:pending[-1].end_offset
                    ])
                    if count > self.settings.chunk_hard_max_tokens or (
                        current >= self.settings.chunk_target_tokens
                        and count > self.settings.chunk_soft_max_tokens
                    ):
                        chunks.append(self._chunk(document, source, section, pending, len(chunks)))
                        pending = []
                pending.append(unit)
            if pending:
                chunks.append(self._chunk(document, source, section, pending, len(chunks)))
        tree = self.tree_builder.build(document, chunks)
        return ChunkingResult(chunks=tree.content_chunks(), section_tree=tree)

    def _validate_coverage(self, source):
        cursor = 1
        for section in self.sections:
            if section.start_unit != cursor or section.end_unit > len(source.units):
                raise ValueError("Semantic sections do not cover source units exactly")
            paths = {unit.heading_path for unit in source.units[
                section.start_unit - 1:section.end_unit
            ]}
            if len(paths) != 1:
                raise ValueError("Semantic section crosses heading boundary")
            cursor = section.end_unit + 1
        if cursor != len(source.units) + 1:
            raise ValueError("Semantic sections dropped source units")

    def _chunk(self, document, source, section, units, ordinal, *, piece=None):
        start = piece.start_offset if piece else units[0].start_offset
        end = piece.end_offset if piece else units[-1].end_offset
        text = piece.text if piece else document.text[start:end]
        section_id = sha256(
            f"{source.source_hash}:{section.start_unit}:{section.end_unit}".encode()
        ).hexdigest()
        return TextChunk(
            id=deterministic_chunk_id(document_id=document.document_id, ordinal=ordinal, text=text),
            ordinal=ordinal, text=text, start_offset=start, end_offset=end,
            heading_path=units[0].heading_path, strategy=self.name,
            metadata={
                **document.metadata, "source_hash": source.source_hash,
                "processing_profile": "industrial_networks_llm_v1",
                "semantic_section_id": section_id, "semantic_section": section.model_dump(),
                "unit_ids": [unit.unit_id for unit in units],
                "sentence_ids": [unit.sentence_id for unit in units if unit.sentence_id is not None],
                "pages": list(dict.fromkeys(page for unit in units for page in unit.pages)),
                "protected_kind": units[0].kind if units[0].kind != "prose" else None,
            },
            token_count=self.counter.count(text), language=document.language or "vi",
            provenance={
                "source_start": start, "source_end": end,
                **(piece.provenance if isinstance(piece, ProtectedPiece) else {}),
            },
        )
