"""Build a heading hierarchy without conflating headings and content chunks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from hashlib import sha256

from packages.modules.ingestion.domain.chunking import (
    NormalizedText,
    SectionNode,
    SectionTree,
    TextChunk,
)
from packages.modules.ingestion.services.chunking.markdown_ast import MarkdownAstParser


class SectionTreeBuilder:
    """Attach chunks to deterministic heading nodes parsed from Markdown AST."""

    name = "markdown-structure-v2"

    def __init__(
        self,
        markdown_parser: MarkdownAstParser | None = None,
        *,
        heading_resolver: Callable[
            [Sequence[tuple[int, int, str]]], Sequence[tuple[int, int, str]]
        ] | None = None,
    ) -> None:
        self._markdown_parser = markdown_parser or MarkdownAstParser()
        self._heading_resolver = heading_resolver

    def build(self, document: NormalizedText, chunks: Sequence[TextChunk]) -> SectionTree:
        roots: list[SectionNode] = []
        sections = self._sections(document, roots)
        fallback = self._fallback_section(document, roots, sections)

        for chunk in chunks:
            section = self._section_for_offset(sections, chunk.start_offset) or fallback
            if section is None:
                # Empty Markdown has no content chunks; this branch only protects
                # callers that supply a chunk whose source range cannot be mapped.
                section = self._fallback_section(document, roots, sections, force=True)
                assert section is not None
            attached_chunk = replace(
                chunk,
                heading_path=section.heading_path,
                parent_section_id=section.id,
                metadata={
                    **chunk.metadata,
                    "section_id": section.id,
                    "section_path": list(section.heading_path),
                },
            )
            section.content_chunks.append(attached_chunk)

        return SectionTree(
            document_id=document.document_id,
            strategy=self.name,
            roots=roots,
        )

    def _sections(self, document: NormalizedText, roots: list[SectionNode]) -> list[SectionNode]:
        ast = self._markdown_parser.parse(document.text)
        headings: list[tuple[int, int, str]] = []
        for index, token in enumerate(ast.tokens):
            if token.type != "heading_open" or token.source_start is None:
                continue
            title = ast.tokens[index + 1].content if index + 1 < len(ast.tokens) else ""
            headings.append((token.source_start, int(token.tag[1:]), title.strip()))

        if self._heading_resolver is not None:
            headings = list(self._heading_resolver(headings))

        sections: list[SectionNode] = []
        stack: list[SectionNode] = []
        for position, (start, level, title) in enumerate(headings):
            while stack and stack[-1].level >= level:
                stack.pop()
            path = (*stack[-1].heading_path, title) if stack else (title,)
            parent = stack[-1] if stack else None
            end = self._section_end(headings, position, level, len(document.text))
            node = SectionNode(
                id=self._section_id(document, start, path),
                title=title or None,
                level=level,
                heading_path=path,
                parent_id=parent.id if parent else None,
                source_start=start,
                source_end=end,
            )
            (parent.children if parent else roots).append(node)
            sections.append(node)
            stack.append(node)
        return sections

    @staticmethod
    def _section_end(
        headings: list[tuple[int, int, str]], position: int, level: int, source_end: int
    ) -> int:
        for next_start, next_level, _ in headings[position + 1 :]:
            if next_level <= level:
                return next_start
        return source_end

    def _fallback_section(
        self,
        document: NormalizedText,
        roots: list[SectionNode],
        sections: list[SectionNode],
        *,
        force: bool = False,
    ) -> SectionNode | None:
        if not force and sections and sections[0].source_start == 0:
            return None
        node = SectionNode(
            id=self._section_id(document, 0, ()),
            title=None,
            level=0,
            heading_path=(),
            parent_id=None,
            source_start=0,
            source_end=len(document.text),
        )
        roots.insert(0, node)
        sections.append(node)
        return node

    @staticmethod
    def _section_for_offset(sections: Sequence[SectionNode], offset: int) -> SectionNode | None:
        eligible = [
            section
            for section in sections
            if section.source_start is not None
            and section.source_end is not None
            and section.source_start <= offset < section.source_end
        ]
        return max(eligible, key=lambda section: section.level, default=None)

    @staticmethod
    def _section_id(document: NormalizedText, start: int, path: tuple[str, ...]) -> str:
        value = ":".join((document.document_id, str(start), *path))
        return f"section:{sha256(value.encode('utf-8')).hexdigest()}"
