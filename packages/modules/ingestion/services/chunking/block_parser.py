"""Normalize Markdown AST into source-preserving blocks for later routing."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from packages.modules.ingestion.domain.chunking import (
    ChunkContentType,
    MarkdownBlock,
    SectionNode,
    SectionTree,
)
from packages.modules.ingestion.services.chunking.markdown_ast import (
    MarkdownAstDocument,
    MarkdownAstParser,
    MarkdownAstToken,
)
from packages.modules.ingestion.services.chunking.token_counter import TokenCounter

# A line that is a bare list marker with no item text (e.g. a PDF
# table-of-contents number "1." that Docling emits on its own line). markdown-it
# parses a run of these as an empty ordered/bullet list that carries no content.
_MARKER_ONLY_LIST_LINE = re.compile(r"^\s*(?:[-+*]|\d+[.)])\s*$")


class MarkdownBlockParser:
    """Classify protected blocks and group compatible prose without splitting it."""

    def __init__(
        self, *, markdown_parser: MarkdownAstParser | None = None, token_counter: TokenCounter
    ) -> None:
        self._markdown_parser = markdown_parser or MarkdownAstParser()
        self._token_counter = token_counter

    def parse(self, source: str, section_tree: SectionTree) -> tuple[MarkdownBlock, ...]:
        """Return ordered blocks; headings remain section metadata, not blocks."""

        ast = self._markdown_parser.parse(source)
        candidates = self._candidates(ast)
        raw_blocks = tuple(
            self._block_from_span(source, section_tree, content_type, start, end, language)
            for content_type, start, end, language in candidates
            if source[start:end].strip()
        )
        return self._group_consecutive_prose(raw_blocks, source)

    def _candidates(
        self, ast: MarkdownAstDocument
    ) -> tuple[tuple[ChunkContentType, int, int, str | None], ...]:
        protected = self._protected_spans(ast)
        candidates: list[tuple[ChunkContentType, int, int, str | None]] = list(protected)
        for token in ast.tokens:
            if token.type != "paragraph_open":
                continue
            span = self._span(token)
            if span is None or self._contained_by(span, protected):
                continue
            text = ast.source[span[0] : span[1]]
            content_type = (
                ChunkContentType.OTHER
                if self._is_malformed_table_candidate(text)
                else ChunkContentType.PROSE
            )
            candidates.append((content_type, *span, None))
        candidates.sort(key=lambda candidate: (candidate[1], -(candidate[2] - candidate[1])))
        return tuple(self._non_overlapping(candidates))

    def _protected_spans(
        self, ast: MarkdownAstDocument
    ) -> tuple[tuple[ChunkContentType, int, int, str | None], ...]:
        candidates: list[tuple[ChunkContentType, int, int, str | None]] = []
        # markdown-it maps ``table_open`` to only part of a table on some
        # inputs. Scan the source once so tables remain protected whole blocks.
        candidates.extend(self._table_spans(ast.source))
        for token in ast.tokens:
            span = self._span(token)
            if span is None:
                continue
            if token.type in {"fence", "code_block"}:
                candidates.append((ChunkContentType.CODE, *span, self._fence_language(token.info)))
            elif token.type == "table_open":
                # markdown-it accepts a wider delimiter grammar than the
                # deterministic table splitter. Preserve such a table-shaped
                # block as ``other`` rather than dropping it or routing it as
                # a table whose schema we cannot safely reproduce.
                if not self._contained_by(span, candidates):
                    candidates.append((ChunkContentType.OTHER, *span, None))
            elif token.type in {"bullet_list_open", "ordered_list_open"}:
                # markdown-it treats a bare enumeration marker on its own line
                # (a mangled table-of-contents number such as "1." with no item
                # text) as an empty ordered list. Preserve it as ``other`` rather
                # than dropping source text or treating it as a valid list.
                if self._is_marker_only_list(ast.source[span[0] : span[1]]):
                    candidates.append((ChunkContentType.OTHER, *span, None))
                else:
                    candidates.append((ChunkContentType.LIST, *span, None))
            elif token.type in {"blockquote_open", "html_block", "hr"}:
                candidates.append((ChunkContentType.OTHER, *span, None))
        return tuple(self._non_overlapping(candidates))

    @staticmethod
    def _table_spans(source: str) -> tuple[tuple[ChunkContentType, int, int, str | None], ...]:
        lines = source.splitlines(keepends=True)
        offsets: list[int] = []
        offset = 0
        for line in lines:
            offsets.append(offset)
            offset += len(line)
        spans: list[tuple[ChunkContentType, int, int, str | None]] = []
        index = 0
        while index + 1 < len(lines):
            delimiter_index = index + 1
            while (
                delimiter_index < len(lines)
                and MarkdownBlockParser._is_table_row(lines[delimiter_index])
                and not MarkdownBlockParser._is_table_delimiter(lines[delimiter_index])
            ):
                delimiter_index += 1
            if delimiter_index >= len(lines) or not MarkdownBlockParser._is_valid_table_header(
                lines[index], lines[delimiter_index]
            ):
                index += 1
                continue
            start = offsets[index]
            end_index = delimiter_index + 1
            while end_index < len(lines) and MarkdownBlockParser._is_table_row(lines[end_index]):
                end_index += 1
            end = offsets[end_index] if end_index < len(offsets) else len(source)
            spans.append((ChunkContentType.TABLE, start, end, None))
            index = end_index
        return tuple(spans)

    @staticmethod
    def _is_table_delimiter(line: str) -> bool:
        cells = line.strip().strip("|").split("|")
        return bool(cells) and all(re.fullmatch(r"\s*:?-{3,}:?\s*", cell) for cell in cells)

    @staticmethod
    def _is_delimiter_candidate(line: str) -> bool:
        """True only for a row that looks like a GFM delimiter attempt."""
        cells = line.strip().strip("|").split("|")
        return bool(cells) and all(re.fullmatch(r"\s*:?-+\s*:?\s*", cell) for cell in cells)

    @staticmethod
    def _table_cell_count(line: str) -> int:
        return len(line.strip().strip("|").split("|"))

    @staticmethod
    def _is_valid_table_header(header: str, delimiter: str) -> bool:
        return "|" in header and MarkdownBlockParser._is_table_delimiter(
            delimiter
        ) and MarkdownBlockParser._table_cell_count(
            header
        ) == MarkdownBlockParser._table_cell_count(delimiter)

    @staticmethod
    def _is_table_row(line: str) -> bool:
        stripped = line.strip()
        return stripped.startswith("|") and "|" in stripped[1:]

    @staticmethod
    def _is_marker_only_list(text: str) -> bool:
        """True when every non-blank line is a bare list marker with no item text."""
        lines = [line for line in text.splitlines() if line.strip()]
        return bool(lines) and all(_MARKER_ONLY_LIST_LINE.match(line) for line in lines)

    @staticmethod
    def _is_malformed_table_candidate(text: str) -> bool:
        """Identify a pipe block with an attempted but invalid GFM delimiter.

        Headerless pipe rows are intentionally left as prose: an adjacent
        valid table can recover them as a continuation.  Only a would-be
        delimiter that is malformed is an ambiguous table candidate.
        """
        rows = [line for line in text.splitlines() if line.strip()]
        return (
            len(rows) >= 2
            and MarkdownBlockParser._is_table_row(rows[0])
            and MarkdownBlockParser._is_table_row(rows[1])
            and MarkdownBlockParser._is_delimiter_candidate(rows[1])
            and not MarkdownBlockParser._is_valid_table_header(rows[0], rows[1])
        )

    def _block_from_span(
        self,
        source: str,
        section_tree: SectionTree,
        content_type: ChunkContentType,
        start: int,
        end: int,
        language: str | None,
    ) -> MarkdownBlock:
        text = source[start:end]
        fallback_reason: str | None = None
        original_candidate_type: str | None = None
        if content_type is ChunkContentType.CODE and not self._is_balanced_fence(text):
            fallback_reason = "unbalanced_fence"
            original_candidate_type = ChunkContentType.CODE.value
            content_type = ChunkContentType.OTHER
        elif content_type is ChunkContentType.OTHER and self._is_marker_only_list(text):
            fallback_reason = "marker_only_list"
            original_candidate_type = ChunkContentType.LIST.value
        elif content_type is ChunkContentType.OTHER and self._is_malformed_table_candidate(text):
            fallback_reason = "malformed_table_candidate"
            original_candidate_type = ChunkContentType.TABLE.value

        section = self._section_for_offset(section_tree, start)
        paragraph_count = 1 if content_type is ChunkContentType.PROSE else 0
        provenance: dict[str, object] = {"source_start": start, "source_end": end}
        if fallback_reason is not None:
            provenance.update(
                {
                    "classification": "fallback",
                    "fallback_reason": fallback_reason,
                    "original_candidate_type": original_candidate_type,
                }
            )
        return MarkdownBlock(
            content_type=content_type,
            text=text,
            start_offset=start,
            end_offset=end,
            section_id=section.id if section else None,
            section_path=section.heading_path if section else (),
            token_count=self._token_counter.count(text),
            paragraph_count=paragraph_count,
            language=language,
            provenance=provenance,
        )

    def _group_consecutive_prose(
        self, blocks: Sequence[MarkdownBlock], source: str
    ) -> tuple[MarkdownBlock, ...]:
        grouped: list[MarkdownBlock] = []
        for block in blocks:
            previous = grouped[-1] if grouped else None
            continuation_header = self._continuation_table_header(previous, block, source)
            if continuation_header is not None:
                grouped.append(
                    MarkdownBlock(
                        content_type=ChunkContentType.TABLE,
                        text=block.text,
                        start_offset=block.start_offset,
                        end_offset=block.end_offset,
                        section_id=block.section_id,
                        section_path=block.section_path,
                        token_count=block.token_count,
                        language=block.language,
                        provenance={
                            **block.provenance,
                            "table_continuation": True,
                            "table_continuation_header": continuation_header,
                        },
                    )
                )
                continue
            if (
                previous is not None
                and previous.content_type is ChunkContentType.PROSE
                and block.content_type is ChunkContentType.PROSE
                and previous.section_id == block.section_id
                and source[previous.end_offset : block.start_offset].strip() == ""
            ):
                start, end = previous.start_offset, block.end_offset
                text = source[start:end]
                grouped[-1] = MarkdownBlock(
                    content_type=ChunkContentType.PROSE,
                    text=text,
                    start_offset=start,
                    end_offset=end,
                    section_id=previous.section_id,
                    section_path=previous.section_path,
                    token_count=self._token_counter.count(text),
                    paragraph_count=previous.paragraph_count + block.paragraph_count,
                    provenance={
                        "source_start": start,
                        "source_end": end,
                        "grouped_paragraphs": previous.paragraph_count + block.paragraph_count,
                    },
                )
            else:
                grouped.append(block)
        return tuple(grouped)

    def _continuation_table_header(
        self, previous: MarkdownBlock | None, current: MarkdownBlock, source: str
    ) -> str | None:
        """Recover a headerless row run immediately following a Markdown table.

        Normalize can emit a table continued after a page break without
        repeating its header.  Treating that run as prose loses its schema.
        This deliberately requires an adjacent table in the same section so a
        pipe-delimited paragraph is never reclassified on its own.
        """

        if (
            previous is None
            or previous.content_type is not ChunkContentType.TABLE
            or current.content_type is not ChunkContentType.PROSE
            or previous.section_id != current.section_id
            or source[previous.end_offset : current.start_offset].strip()
        ):
            return None
        rows = [line for line in current.text.splitlines() if line.strip()]
        if not rows or not all(self._is_table_row(line) for line in rows):
            return None
        inherited_header = previous.provenance.get("table_continuation_header")
        if isinstance(inherited_header, str):
            return inherited_header
        table_lines = previous.text.splitlines()
        if len(table_lines) < 2 or not self._is_table_delimiter(table_lines[1]):
            return None
        return "\n".join(table_lines[:2])

    @staticmethod
    def _span(token: MarkdownAstToken) -> tuple[int, int] | None:
        if token.source_start is None or token.source_end is None:
            return None
        return token.source_start, token.source_end

    @staticmethod
    def _fence_language(info: str) -> str | None:
        parts = info.split(maxsplit=1)
        language = parts[0].strip() if parts else ""
        return language or None

    @staticmethod
    def _is_balanced_fence(text: str) -> bool:
        lines = text.splitlines()
        if len(lines) < 2:
            return False
        opener = lines[0].lstrip()
        marker = opener[:3]
        return marker in {"```", "~~~"} and lines[-1].strip().startswith(marker)

    @staticmethod
    def _contained_by(
        span: tuple[int, int], protected: Iterable[tuple[ChunkContentType, int, int, str | None]]
    ) -> bool:
        start, end = span
        return any(
            candidate_start <= start and end <= candidate_end
            for _, candidate_start, candidate_end, _ in protected
        )

    @staticmethod
    def _non_overlapping(
        candidates: Iterable[tuple[ChunkContentType, int, int, str | None]],
    ) -> Iterable[tuple[ChunkContentType, int, int, str | None]]:
        accepted: list[tuple[ChunkContentType, int, int, str | None]] = []
        for candidate in candidates:
            _, start, end, _ = candidate
            if any(
                existing_start <= start and end <= existing_end
                for _, existing_start, existing_end, _ in accepted
            ):
                continue
            accepted.append(candidate)
        return accepted

    @staticmethod
    def _section_for_offset(section_tree: SectionTree, offset: int) -> SectionNode | None:
        eligible = [
            section
            for section in section_tree.iter_sections()
            if section.source_start is not None
            and section.source_end is not None
            and section.source_start <= offset < section.source_end
        ]
        return max(eligible, key=lambda section: section.level, default=None)
