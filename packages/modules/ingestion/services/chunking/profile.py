"""Aggregate Markdown block measurements without logging source content."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from packages.modules.ingestion.domain.chunking import (
    ChunkContentType,
    MarkdownBlock,
    MarkdownProfile,
    SectionTree,
)
from packages.modules.ingestion.services.chunking.token_counter import TokenCounter


class MarkdownProfileBuilder:
    """Build deterministic routing metrics from normalized Markdown blocks."""

    def __init__(self, *, token_counter: TokenCounter) -> None:
        self._token_counter = token_counter

    def build(
        self, *, source: str, section_tree: SectionTree, blocks: Sequence[MarkdownBlock]
    ) -> MarkdownProfile:
        section_tokens: defaultdict[str, int] = defaultdict(int)
        for block in blocks:
            if block.section_id:
                section_tokens[block.section_id] += block.token_count

        sections = tuple(section_tree.iter_sections())
        sizes = tuple((section.id, section_tokens[section.id]) for section in sections)
        largest_section_tokens = max((size for _, size in sizes), default=0)
        total_tokens = self._token_counter.count(source)

        def totals(content_type: ChunkContentType) -> tuple[int, int]:
            matching = tuple(block for block in blocks if block.content_type is content_type)
            return len(matching), sum(block.token_count for block in matching)

        code_count, code_tokens = totals(ChunkContentType.CODE)
        table_count, table_tokens = totals(ChunkContentType.TABLE)
        list_count, list_tokens = totals(ChunkContentType.LIST)
        return MarkdownProfile(
            total_tokens=total_tokens,
            heading_count=sum(1 for section in sections if section.level > 0),
            section_count=len(sections),
            heading_levels=tuple(section.level for section in sections if section.level > 0),
            section_token_sizes=sizes,
            largest_section_tokens=largest_section_tokens,
            largest_section_ratio=(largest_section_tokens / total_tokens) if total_tokens else 0.0,
            paragraph_count=sum(block.paragraph_count for block in blocks),
            code_block_count=code_count,
            code_tokens=code_tokens,
            code_ratio=(code_tokens / total_tokens) if total_tokens else 0.0,
            table_count=table_count,
            table_tokens=table_tokens,
            table_ratio=(table_tokens / total_tokens) if total_tokens else 0.0,
            list_count=list_count,
            list_tokens=list_tokens,
            list_ratio=(list_tokens / total_tokens) if total_tokens else 0.0,
        )
