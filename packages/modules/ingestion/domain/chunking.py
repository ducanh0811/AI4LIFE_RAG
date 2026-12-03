"""Framework-free types exchanged by chunking strategies and their router."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256


class NormalizedTextFormat(StrEnum):
    """Logical format of normalized text, independent of the source file MIME type."""

    MARKDOWN = "markdown"


class ChunkContentType(StrEnum):
    """Source block categories used to select a later chunking strategy."""

    PROSE = "prose"
    CODE = "code"
    TABLE = "table"
    LIST = "list"
    OTHER = "other"


def deterministic_chunk_id(*, document_id: str, ordinal: int, text: str) -> str:
    """Return the stable identifier for a document chunk position and content."""

    return sha256(":".join((document_id, str(ordinal), text)).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class NormalizedText:
    """The minimum normalized-document context required to make chunks traceable."""

    text: str
    document_id: str = field(default="document", init=False)
    normalized_format: NormalizedTextFormat = NormalizedTextFormat.MARKDOWN
    language: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class TextChunk:
    """A deterministic, source-addressable unit for later embedding and indexing."""

    id: str
    ordinal: int
    text: str
    start_offset: int
    end_offset: int
    heading_path: tuple[str, ...]
    strategy: str
    metadata: dict[str, object]
    content_type: str = "prose"
    token_count: int = 0
    parent_section_id: str | None = None
    language: str | None = None
    context_prefix: str | None = None
    provenance: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class MarkdownBlock:
    """A source-preserving block or compatible group, not yet an index chunk."""

    content_type: ChunkContentType
    text: str
    start_offset: int
    end_offset: int
    section_id: str | None
    section_path: tuple[str, ...]
    token_count: int
    paragraph_count: int = 0
    language: str | None = None
    provenance: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class MarkdownProfile:
    """Safe aggregate measurements used by future Markdown routing decisions."""

    total_tokens: int
    heading_count: int
    section_count: int
    heading_levels: tuple[int, ...]
    section_token_sizes: tuple[tuple[str, int], ...]
    largest_section_tokens: int
    largest_section_ratio: float
    paragraph_count: int
    code_block_count: int
    code_tokens: int
    code_ratio: float
    table_count: int
    table_tokens: int
    table_ratio: float
    list_count: int
    list_tokens: int
    list_ratio: float


@dataclass(frozen=True)
class MarkdownAnalysis:
    """Block normalization and profile produced without changing index output."""

    blocks: tuple[MarkdownBlock, ...]
    profile: MarkdownProfile


@dataclass
class SectionNode:
    """A heading-derived context node, independent from vectorizable content."""

    id: str
    title: str | None
    level: int
    heading_path: tuple[str, ...]
    parent_id: str | None
    source_start: int | None = None
    source_end: int | None = None
    content_chunks: list[TextChunk] = field(default_factory=list)
    children: list[SectionNode] = field(default_factory=list)


@dataclass
class SectionTree:
    """Pseudo tree representation ready to become a graph projection later."""

    strategy: str
    roots: list[SectionNode]
    document_id: str = "document"

    def iter_sections(self):
        """Yield section nodes in source order without treating them as chunks."""

        def walk(nodes: list[SectionNode]):
            for node in nodes:
                yield node
                yield from walk(node.children)

        yield from walk(self.roots)

    def iter_content_items(self):
        """Yield ``(section, chunk)`` pairs in source order for downstream stages."""

        items = [(node, chunk) for node in self.iter_sections() for chunk in node.content_chunks]
        yield from sorted(items, key=lambda item: item[1].ordinal)

    def content_chunks(self) -> tuple[TextChunk, ...]:
        """Return the only chunks eligible for enrichment and indexing."""

        return tuple(chunk for _, chunk in self.iter_content_items())

    def edges(self) -> list[tuple[str, str]]:
        """Return ``(parent_id, child_id)`` pairs for a future Neo4j writer."""
        pairs: list[tuple[str, str]] = []

        def visit(node: SectionNode) -> None:
            for child in node.children:
                pairs.append((node.id, child.id))
                visit(child)

        for root in self.roots:
            visit(root)
        return pairs

    def as_dict(self) -> dict[str, object]:
        """Small serializable projection intended for pseudo tests and logs."""

        def serialize(node: SectionNode) -> dict[str, object]:
            return {
                "id": node.id,
                "title": node.title,
                "level": node.level,
                "heading_path": list(node.heading_path),
                "parent_id": node.parent_id,
                "source_start": node.source_start,
                "source_end": node.source_end,
                "content_chunks": [
                    {
                        "id": chunk.id,
                        "ordinal": chunk.ordinal,
                        "text": chunk.text,
                        "start_offset": chunk.start_offset,
                        "end_offset": chunk.end_offset,
                        "heading_path": list(chunk.heading_path),
                        "strategy": chunk.strategy,
                        "content_type": chunk.content_type,
                        "token_count": chunk.token_count,
                        "parent_section_id": chunk.parent_section_id,
                        "metadata": chunk.metadata,
                    }
                    for chunk in node.content_chunks
                ],
                "children": [serialize(child) for child in node.children],
            }

        return {
            "document_id": self.document_id,
            "strategy": self.strategy,
            "roots": [serialize(root) for root in self.roots],
        }


@dataclass(frozen=True)
class ChunkingResult:
    """Output of a strategy: flat text chunks plus their navigable section tree."""

    chunks: tuple[TextChunk, ...]
    section_tree: SectionTree
    analysis: MarkdownAnalysis | None = None
    fallback_counts: Mapping[str, int] = field(default_factory=dict)
