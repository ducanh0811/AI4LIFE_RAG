"""Deterministic, block-aware Markdown chunking for normalized documents."""

# ruff: noqa: E501

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from packages.logging import get_logger
from packages.modules.ingestion.core.config import Settings, get_settings
from packages.modules.ingestion.core.metrics import record_chunk_fallback
from packages.modules.ingestion.domain.chunking import (
    ChunkContentType,
    ChunkingResult,
    MarkdownAnalysis,
    MarkdownBlock,
    NormalizedText,
    TextChunk,
    deterministic_chunk_id,
)
from packages.modules.ingestion.domain.semantic import ProtectedPiece
from packages.modules.ingestion.services.chunking.block_parser import MarkdownBlockParser
from packages.modules.ingestion.services.chunking.chunk_validator import ChunkValidator
from packages.modules.ingestion.services.chunking.profile import MarkdownProfileBuilder
from packages.modules.ingestion.services.chunking.section_tree import SectionTreeBuilder
from packages.modules.ingestion.services.chunking.semantic_prose import (
    SemanticPiece,
    SemanticProseChunker,
    SemanticSplitResult,
)
from packages.modules.ingestion.services.chunking.token_counter import (
    RegexTokenCounter,
    TokenCounter,
)
from packages.modules.ingestion.services.encoding.dense import DenseEncoder

_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
_LINE_BREAK = re.compile(r"\n")
_WHITESPACE_BREAK = re.compile(r"\s+")
_CODE_BOUNDARY = re.compile(r"(?=^\s*(?:async\s+def|def|class)\s+)", re.MULTILINE)
_BLANK_LINE = re.compile(r"\n[ \t]*\n+")
_LIST_ITEM = re.compile(r"^(?P<indent>[ \t]*)(?:[-+*]|\d+[.)])\s+", re.MULTILINE)

logger = get_logger(__name__)


@dataclass(frozen=True)
class _Piece:
    text: str
    start_offset: int
    end_offset: int
    provenance: dict[str, object]
    cell_source_starts: tuple[int, ...] | None = None


class _SpecializedSplitFallback(Exception):
    """An expected inability to preserve a protected block's schema."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class _TableRow:
    piece: _Piece
    cells: tuple[str, ...]


@dataclass(frozen=True)
class _TableLayout:
    header_cells: tuple[str, ...]
    delimiter_cells: tuple[str, ...]
    rows: tuple[_TableRow, ...]
    table_id: str
    logical_header_id: str


class _TableRowFragmenter:
    """Split an oversized GFM row while retaining a complete row on every part.

    Splitting the rendered Markdown line itself is unsafe: a word boundary can
    leave one fragment with an opening pipe and the next without its cells.
    This object works on parsed cells instead, emitting a complete row with
    empty sibling cells for each fragment.  Consequently every result remains
    a syntactically addressable GFM row and each source cell value is emitted
    once.
    """

    def __init__(self, *, token_counter: TokenCounter, hard_max_tokens: int) -> None:
        self._token_counter = token_counter
        self._hard_max_tokens = hard_max_tokens

    def split(
        self,
        *,
        header: str,
        row: _Piece,
        provenance: dict[str, object] | None,
    ) -> tuple[_Piece, ...]:
        header_lines = header.splitlines()
        if len(header_lines) != 2:
            raise _SpecializedSplitFallback("table_schema_unrepresentable")
        header_cells = MarkdownStructureChunker._table_cells(header_lines[0])
        row_cells = MarkdownStructureChunker._table_cells(row.text)
        if not header_cells or len(row_cells) != len(header_cells):
            raise _SpecializedSplitFallback("table_schema_unrepresentable")

        fragments: list[_Piece] = []
        emitted_value = False
        for column_index, cell in enumerate(row_cells):
            if not cell:
                continue
            emitted_value = True
            for value, start, end in self._split_cell(header, row, row_cells, column_index):
                cells = ["" for _ in row_cells]
                cells[column_index] = value
                fragments.append(self._piece(header, row, cells, provenance, start, end))
        if not emitted_value:
            fragments.append(
                self._piece(header, row, ["" for _ in row_cells], provenance, 0, len(row.text))
            )
        return tuple(fragments)

    def _split_cell(
        self, header: str, row: _Piece, row_cells: Sequence[str], column_index: int
    ) -> tuple[tuple[str, int, int], ...]:
        matches = tuple(re.finditer(r"\S+", row_cells[column_index]))
        search_from = 0
        cell_start = -1
        for cell in row_cells[: column_index + 1]:
            cell_start = row.text.find(cell, search_from)
            if cell_start < 0:
                break
            search_from = cell_start + len(cell)
        if cell_start < 0:
            raise _SpecializedSplitFallback("table_schema_unrepresentable")
        if row.cell_source_starts is not None:
            cell_start = row.cell_source_starts[column_index] - row.start_offset
        values: list[tuple[str, int, int]] = []
        current: list[str] = []
        current_start: int | None = None
        current_end: int | None = None
        for match in matches:
            word = match.group()
            candidate = " ".join((*current, word))
            if self._fits(header, row_cells, column_index, candidate):
                current.append(word)
                current_start = match.start() if current_start is None else current_start
                current_end = match.end()
                continue
            if not current:
                raise _SpecializedSplitFallback("table_cell_exceeds_chunk_budget")
            assert current_start is not None and current_end is not None
            values.append((" ".join(current), cell_start + current_start, cell_start + current_end))
            current = [word]
            current_start, current_end = match.start(), match.end()
            if not self._fits(header, row_cells, column_index, word):
                raise _SpecializedSplitFallback("table_cell_exceeds_chunk_budget")
        if current:
            assert current_start is not None and current_end is not None
            values.append((" ".join(current), cell_start + current_start, cell_start + current_end))
        return tuple(values)

    def _fits(self, header: str, row_cells: Sequence[str], column_index: int, value: str) -> bool:
        cells = ["" for _ in row_cells]
        cells[column_index] = value
        text = "\n".join((header, MarkdownStructureChunker._render_table_line(cells)))
        return self._token_counter.count(text) <= self._hard_max_tokens

    @staticmethod
    def _piece(
        header: str,
        row: _Piece,
        cells: Sequence[str],
        provenance: dict[str, object] | None,
        relative_start: int,
        relative_end: int,
    ) -> _Piece:
        return _Piece(
            text="\n".join((header, MarkdownStructureChunker._render_table_line(cells))),
            start_offset=row.start_offset + relative_start,
            end_offset=row.start_offset + relative_end,
            provenance={
                **(provenance or {}),
                "source_start": row.start_offset + relative_start,
                "source_end": row.start_offset + relative_end,
                "synthetic_table_header": True,
                "oversized_table_row_fragment": True,
            },
        )


class MarkdownStructureChunker:
    """Route Markdown blocks to deterministic, protected splitters.

    The historical class name is retained for compatibility. Headings are built
    into ``SectionTree`` context before routing and never become vector chunks.
    """

    name = "markdown-block-router-v1"

    def __init__(
        self,
        section_tree_builder: SectionTreeBuilder | None = None,
        token_counter: TokenCounter | None = None,
        block_parser: MarkdownBlockParser | None = None,
        profile_builder: MarkdownProfileBuilder | None = None,
        settings: Settings | None = None,
        dense_encoder: DenseEncoder | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._section_tree_builder = section_tree_builder or SectionTreeBuilder()
        self._token_counter = token_counter or RegexTokenCounter()
        self._block_parser = block_parser or MarkdownBlockParser(token_counter=self._token_counter)
        self._profile_builder = profile_builder or MarkdownProfileBuilder(
            token_counter=self._token_counter
        )
        self._semantic_prose_chunker = SemanticProseChunker(
            dense_encoder=dense_encoder,
            token_counter=self._token_counter,
            settings=self._settings,
        )
        self._chunk_validator = ChunkValidator(
            token_counter=self._token_counter,
            settings=self._settings,
        )
        self._table_row_fragmenter = _TableRowFragmenter(
            token_counter=self._token_counter,
            hard_max_tokens=self._settings.chunk_hard_max_tokens,
        )

    def chunk(self, document: NormalizedText) -> ChunkingResult:
        initial_tree = self._section_tree_builder.build(document, ())
        analysis = self._analysis(document, initial_tree)
        routed_chunks, fallback_counts = self._route_blocks(document, analysis.blocks)
        normalized_chunks = self._chunk_validator.normalize_routed(document, routed_chunks)
        section_tree = self._section_tree_builder.build(document, normalized_chunks)
        self._chunk_validator.validate_attached(section_tree.content_chunks())
        return ChunkingResult(
            chunks=section_tree.content_chunks(),
            section_tree=section_tree,
            analysis=analysis,
            fallback_counts=dict(fallback_counts),
        )

    def _analysis(self, document: NormalizedText, section_tree) -> MarkdownAnalysis:
        blocks = self._block_parser.parse(document.text, section_tree)
        return MarkdownAnalysis(
            blocks=blocks,
            profile=self._profile_builder.build(
                source=document.text, section_tree=section_tree, blocks=blocks
            ),
        )

    def split_protected(self, block: MarkdownBlock) -> tuple[ProtectedPiece, ...]:
        """Expose schema-preserving block splitting to document-specific planners."""
        if block.content_type is ChunkContentType.PROSE:
            raise ValueError("split_protected does not accept prose")
        try:
            pieces, _ = self._route_block(block)
        except _SpecializedSplitFallback as error:
            raise ValueError(f"Protected block cannot preserve its schema: {error.reason}") from error
        self._validate_strategy_output(block, pieces)
        return tuple(ProtectedPiece(
            piece.text, piece.start_offset, piece.end_offset, piece.provenance,
        ) for piece in pieces)

    def _route_blocks(
        self, document: NormalizedText, blocks: Sequence[MarkdownBlock]
    ) -> tuple[tuple[TextChunk, ...], Counter[str]]:
        chunks: list[TextChunk] = []
        fallback_counts: Counter[str] = Counter()
        previous: MarkdownBlock | None = None
        for block in blocks:
            context_prefix = self._context_prefix(previous, block)
            routed_block = block
            try:
                pieces, strategy = self._route_block(block)
            except _SpecializedSplitFallback as exc:
                # Parsing/classification is advisory. A specialised splitter
                # can refuse to recreate a protected schema under the active
                # token budget; retain the original source as ``other`` rather
                # than rejecting an otherwise usable normalized document.
                routed_block = self._fallback_to_other(block, exc.reason)
                pieces = self._split_source(
                    routed_block.text,
                    routed_block.start_offset,
                    (_LINE_BREAK, _WHITESPACE_BREAK),
                )
                strategy = self._strategy_for(routed_block.content_type)
            self._validate_strategy_output(routed_block, pieces)
            fallback_reason = routed_block.provenance.get("fallback_reason")
            if isinstance(fallback_reason, str):
                fallback_counts[fallback_reason] += 1
                original_type = routed_block.provenance.get("original_candidate_type")
                record_chunk_fallback(
                    reason=fallback_reason,
                    original_candidate_type=(
                        original_type
                        if isinstance(original_type, str)
                        else block.content_type.value
                    ),
                )
            for piece in pieces:
                ordinal = len(chunks)
                chunks.append(
                    TextChunk(
                        id=deterministic_chunk_id(
                            document_id=document.document_id,
                            ordinal=ordinal,
                            text=piece.text,
                        ),
                        ordinal=ordinal,
                        text=piece.text,
                        start_offset=piece.start_offset,
                        end_offset=piece.end_offset,
                        heading_path=routed_block.section_path,
                        strategy=strategy,
                        metadata={
                            key: value
                            for key, value in document.metadata.items()
                            if key in {"source_uri", "ingestion_job_id"}
                        },
                        content_type=routed_block.content_type.value,
                        token_count=self._token_counter.count(piece.text),
                        language=routed_block.language or document.language,
                        context_prefix=context_prefix,
                        provenance={
                            **routed_block.provenance,
                            **piece.provenance,
                            "block_content_type": routed_block.content_type.value,
                        },
                    )
                )
            previous = routed_block
        return tuple(chunks), fallback_counts

    @staticmethod
    def _fallback_to_other(block: MarkdownBlock, reason: str) -> MarkdownBlock:
        logger.warning(
            "chunking.specialized_splitter_fallback",
            original_candidate_type=block.content_type.value,
            fallback_reason=reason,
        )
        return replace(
            block,
            content_type=ChunkContentType.OTHER,
            provenance={
                **block.provenance,
                "classification": "fallback",
                "fallback_reason": reason,
                "original_candidate_type": block.content_type.value,
            },
        )

    def _validate_strategy_output(self, block: MarkdownBlock, pieces: Sequence[_Piece]) -> None:
        """Fail closed when a deterministic splitter violates its hard contract.

        This is intentionally local to each routed block. Cross-chunk merging
        and global pathological-chunk validation are deferred to Phase 6.
        """

        if not pieces:
            raise ValueError(f"{block.content_type.value} routing emitted no chunks")
        for piece in pieces:
            if not piece.text.strip():
                raise ValueError(f"{block.content_type.value} routing emitted an empty chunk")
            if self._token_counter.count(piece.text) > self._settings.chunk_hard_max_tokens:
                raise ValueError(
                    f"{block.content_type.value} routing exceeded CHUNK_HARD_MAX_TOKENS"
                )

    def _route_block(self, block: MarkdownBlock) -> tuple[tuple[_Piece, ...], str]:
        if not block.text.strip():
            return (), self._strategy_for(block.content_type)
        # A source table continued after a page break has no local delimiter;
        # route it through the table splitter even when its rows fit alone so
        # the inherited schema is restored in the vector text.
        if block.content_type is ChunkContentType.TABLE and block.provenance.get(
            "table_continuation_header"
        ):
            return self._split_table(block), self._strategy_for(block.content_type)
        if block.token_count <= self._settings.chunk_hard_max_tokens:
            return (self._source_piece(block.text, block.start_offset),), self._strategy_for(
                block.content_type
            )
        if block.content_type is ChunkContentType.PROSE:
            semantic = self._semantic_prose_chunker.split(block)
            self._log_semantic_result(block, semantic)
            if semantic.pieces is not None:
                return (
                    tuple(self._piece_from_semantic(piece) for piece in semantic.pieces),
                    "markdown-prose-semantic-v1",
                )
            return (
                self._split_source(
                    block.text,
                    block.start_offset,
                    (_BLANK_LINE, _SENTENCE_BREAK, _LINE_BREAK, _WHITESPACE_BREAK),
                ),
                self._strategy_for(block.content_type),
            )
        if block.content_type is ChunkContentType.CODE:
            return self._split_code(block), self._strategy_for(block.content_type)
        if block.content_type is ChunkContentType.TABLE:
            return self._split_table(block), self._strategy_for(block.content_type)
        if block.content_type is ChunkContentType.LIST:
            return self._split_list(block), self._strategy_for(block.content_type)
        return (
            self._split_source(block.text, block.start_offset, (_LINE_BREAK, _WHITESPACE_BREAK)),
            self._strategy_for(block.content_type),
        )

    @staticmethod
    def _piece_from_semantic(piece: SemanticPiece) -> _Piece:
        return _Piece(
            text=piece.text,
            start_offset=piece.start_offset,
            end_offset=piece.end_offset,
            provenance=piece.provenance,
        )

    @staticmethod
    def _log_semantic_result(block: MarkdownBlock, result: SemanticSplitResult) -> None:
        logger.info(
            "chunking.semantic_prose.routed",
            semantic_candidate=True,
            outcome="success" if result.pieces is not None else "fallback",
            fallback_reason=result.reason,
            block_token_count=block.token_count,
            paragraph_count=result.paragraph_count,
            vector_count=result.vector_count,
            batch_count=result.batch_count,
            elapsed_ms=result.elapsed_ms,
        )

    def _split_code(self, block: MarkdownBlock) -> tuple[_Piece, ...]:
        fenced = self._fenced_parts(block)
        if fenced is None:
            return self._split_source(
                block.text,
                block.start_offset,
                (_CODE_BOUNDARY, _BLANK_LINE, _LINE_BREAK, _WHITESPACE_BREAK),
            )
        opener, body, closer, body_start = fenced
        limit = max(
            1,
            self._settings.chunk_hard_max_tokens - self._token_counter.count(f"{opener}\n{closer}"),
        )
        return tuple(
            _Piece(
                text=f"{opener}\n{piece.text}\n{closer}",
                start_offset=piece.start_offset,
                end_offset=piece.end_offset,
                provenance={
                    **piece.provenance,
                    "synthetic_wrapper": True,
                    "source_fence_open": opener,
                    "source_fence_close": closer,
                },
            )
            for piece in self._split_source(
                body,
                body_start,
                (_CODE_BOUNDARY, _BLANK_LINE, _LINE_BREAK, _WHITESPACE_BREAK),
                hard_limit=limit,
            )
        )

    def _split_table(self, block: MarkdownBlock) -> tuple[_Piece, ...]:
        lines = list(self._line_pieces(block.text, block.start_offset))
        continuation_header = block.provenance.get("table_continuation_header")
        if isinstance(continuation_header, str):
            header = continuation_header
            rows = [row for row in lines if row.text.strip()]
        else:
            delimiter_index = next(
                (index for index, line in enumerate(lines) if self._is_table_delimiter(line.text)),
                None,
            )
            if delimiter_index is None or delimiter_index == 0 or len(lines) <= delimiter_index + 1:
                return self._split_source(
                    block.text, block.start_offset, (_LINE_BREAK, _WHITESPACE_BREAK)
                )
            # ``_source_piece`` trims each line, so the delimiter must be
            # joined explicitly.  Concatenating the two strings corrupts the
            # Markdown delimiter and makes a synthetic header invalid.
            header = "\n".join(line.text for line in lines[: delimiter_index + 1])
            rows = [row for row in lines[delimiter_index + 1 :] if row.text.strip()]
        # A hierarchical source header is represented by consecutive header
        # rows before the delimiter.  Fragments must use one GFM header row,
        # so normalize its logical schema before any vertical fallback can run.
        if len(header.splitlines()) > 2:
            layout = self._table_layout(
                header=header,
                rows=rows,
                table_start=block.start_offset,
                table_end=block.end_offset,
            )
            if layout is not None:
                header = self._render_projection(
                    layout, columns=tuple(range(len(layout.header_cells))), rows=()
                )
        if self._token_counter.count(header) >= self._settings.chunk_hard_max_tokens:
            layout = self._table_layout(
                header=header,
                rows=rows,
                table_start=block.start_offset,
                table_end=block.end_offset,
            )
            if layout is not None:
                horizontal = self._split_wide_table(layout)
                if horizontal:
                    return horizontal
            return self._split_source(
                block.text, block.start_offset, (_LINE_BREAK, _WHITESPACE_BREAK)
            )
        if not rows:
            return (self._source_piece(block.text, block.start_offset),)
        pieces: list[_Piece] = []
        current: list[_Piece] = []
        for row in rows:
            candidate = "\n".join((header, *(piece.text.rstrip("\n") for piece in (*current, row))))
            if (
                current
                and self._token_counter.count(candidate) > self._settings.chunk_hard_max_tokens
            ):
                pieces.append(self._table_piece(header, current))
                current = []
            if (
                self._token_counter.count("\n".join((header, row.text.rstrip("\n"))))
                > self._settings.chunk_hard_max_tokens
            ):
                pieces.extend(
                    self._split_oversized_table_row(
                        header=header,
                        row=row,
                    )
                )
            else:
                current.append(row)
        if current:
            pieces.append(self._table_piece(header, current))
        return tuple(pieces)

    def _table_layout(
        self,
        *,
        header: str,
        rows: Sequence[_Piece],
        table_start: int,
        table_end: int,
    ) -> _TableLayout | None:
        """Return a GFM layout suitable for horizontal projection.

        Multiple header rows are flattened into a single logical GFM header
        when a horizontal projection is emitted (for example ``Region / City``).
        """

        header_lines = header.splitlines()
        if len(header_lines) < 2:
            return None
        delimiter_index = next(
            (index for index, line in enumerate(header_lines) if self._is_table_delimiter(line)),
            None,
        )
        if (
            delimiter_index is None
            or delimiter_index == 0
            or delimiter_index != len(header_lines) - 1
        ):
            return None
        header_rows = tuple(self._table_cells(line) for line in header_lines[:delimiter_index])
        if not header_rows or any(len(row) != len(header_rows[0]) for row in header_rows):
            return None
        header_cells = tuple(
            " / ".join(cell for cell in column if cell) for column in zip(*header_rows, strict=True)
        )
        delimiter_cells = self._table_cells(header_lines[delimiter_index])
        if (
            not header_cells
            or len(header_cells) != len(delimiter_cells)
            or not self._is_table_delimiter(header_lines[delimiter_index])
        ):
            return None
        parsed_rows = tuple(_TableRow(piece=row, cells=self._table_cells(row.text)) for row in rows)
        if not parsed_rows or any(len(row.cells) != len(header_cells) for row in parsed_rows):
            return None
        return _TableLayout(
            header_cells=header_cells,
            delimiter_cells=delimiter_cells,
            rows=parsed_rows,
            table_id=f"table:{table_start}:{table_end}",
            logical_header_id=f"header:{table_start}:{table_start + len(header)}",
        )

    @staticmethod
    def _table_cells(line: str) -> tuple[str, ...]:
        """Split a GFM row without treating an escaped pipe as a separator."""

        stripped = line.strip()
        if stripped.startswith("|"):
            stripped = stripped[1:]
        if stripped.endswith("|") and not stripped.endswith(r"\|"):
            stripped = stripped[:-1]
        cells: list[str] = []
        current: list[str] = []
        escaped = False
        for character in stripped:
            if character == "|" and not escaped:
                cells.append("".join(current).strip())
                current = []
                continue
            current.append(character)
            escaped = character == "\\" and not escaped
            if character != "\\":
                escaped = False
        cells.append("".join(current).strip())
        return tuple(cells)

    @staticmethod
    def _render_table_line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    def _render_projection(
        self,
        layout: _TableLayout,
        *,
        columns: Sequence[int],
        rows: Sequence[_TableRow],
    ) -> str:
        header = self._render_table_line(tuple(layout.header_cells[index] for index in columns))
        delimiter = self._render_table_line(
            tuple(layout.delimiter_cells[index] for index in columns)
        )
        return "\n".join(
            (
                header,
                delimiter,
                *(
                    self._render_table_line(tuple(row.cells[index] for index in columns))
                    for row in rows
                ),
            )
        )

    def _split_wide_table(self, layout: _TableLayout) -> tuple[_Piece, ...]:
        """Project an oversized GFM header while preserving row-major order."""

        column_count = len(layout.header_cells)
        # A trace prefix cannot consume every column: each projection needs a
        # data column that advances through the source schema.
        initial_trace_count = min(3, column_count - 1)
        for trace_count in range(initial_trace_count, 0, -1):
            groups = self._pack_column_ranges(layout, trace_count=trace_count)
            if groups is not None:
                return self._pack_horizontal_row_ranges(
                    layout, trace_count=trace_count, column_groups=groups
                )
        return ()

    def _pack_column_ranges(
        self, layout: _TableLayout, *, trace_count: int
    ) -> tuple[tuple[int, ...], ...] | None:
        """Greedily make the widest local schemas that leave room for a row."""

        trace_columns = tuple(range(trace_count))
        data_columns = tuple(range(trace_count, len(layout.header_cells)))
        groups: list[tuple[int, ...]] = []
        current: list[int] = []
        for column in data_columns:
            candidate = (*current, column)
            columns = (*trace_columns, *candidate)
            # A full projected row can be oversized; the row fragmenter will
            # split its cells later.  What must fit here is the local schema
            # plus one valid (possibly empty) data row.
            if self._projection_shell_fits(layout, columns=columns):
                current.append(column)
                continue
            if not current:
                return None
            groups.append(tuple(current))
            current = [column]
            columns = (*trace_columns, column)
            if not self._projection_shell_fits(layout, columns=columns):
                return None
        if current:
            groups.append(tuple(current))
        return tuple(groups)

    def _projection_shell_fits(self, layout: _TableLayout, *, columns: Sequence[int]) -> bool:
        """Whether a projection can contain a syntactically valid empty row."""

        header = self._render_projection(layout, columns=columns, rows=())
        empty_row = self._render_table_line(tuple("" for _ in columns))
        return (
            self._token_counter.count("\n".join((header, empty_row)))
            <= self._settings.chunk_hard_max_tokens
        )

    def _pack_horizontal_row_ranges(
        self,
        layout: _TableLayout,
        *,
        trace_count: int,
        column_groups: Sequence[Sequence[int]],
    ) -> tuple[_Piece, ...]:
        """Pack shared row ranges, then emit every column group left-to-right."""

        trace_columns = tuple(range(trace_count))
        pieces: list[_Piece] = []
        cursor = 0
        while cursor < len(layout.rows):
            row_end = cursor
            while row_end < len(layout.rows) and self._row_fits_all_partitions(
                layout,
                rows=layout.rows[cursor : row_end + 1],
                trace_columns=trace_columns,
                column_groups=column_groups,
            ):
                row_end += 1
            if row_end == cursor:
                # A single projected row is too large for at least one local
                # schema.  Keep the row-major traversal and reuse the existing
                # non-truncating row fallback for that projection.
                row = layout.rows[cursor]
                original_starts = []
                search_from = 0
                for cell in row.cells:
                    cell_start = row.piece.text.find(cell, search_from)
                    if cell_start < 0:
                        raise _SpecializedSplitFallback("table_schema_unrepresentable")
                    original_starts.append(row.piece.start_offset + cell_start)
                    search_from = cell_start + len(cell)
                for partition_index, data_columns in enumerate(column_groups):
                    columns = (*trace_columns, *data_columns)
                    header = self._render_projection(layout, columns=columns, rows=()).strip()
                    projected_row = _Piece(
                        text=self._render_table_line(tuple(row.cells[index] for index in columns)),
                        start_offset=row.piece.start_offset,
                        end_offset=row.piece.end_offset,
                        cell_source_starts=tuple(original_starts[index] for index in columns),
                        provenance=self._horizontal_provenance(
                            layout,
                            rows=(row,),
                            trace_count=trace_count,
                            data_columns=data_columns,
                            partition_index=partition_index,
                        ),
                    )
                    pieces.extend(
                        self._split_oversized_table_row(
                            header=header,
                            row=projected_row,
                            provenance=projected_row.provenance,
                        )
                    )
                cursor += 1
                continue
            row_range = layout.rows[cursor:row_end]
            for partition_index, data_columns in enumerate(column_groups):
                columns = (*trace_columns, *data_columns)
                pieces.append(
                    self._horizontal_table_piece(
                        layout,
                        rows=row_range,
                        columns=columns,
                        trace_count=trace_count,
                        data_columns=data_columns,
                        partition_index=partition_index,
                    )
                )
            cursor = row_end
        return tuple(pieces)

    def _row_fits_all_partitions(
        self,
        layout: _TableLayout,
        *,
        rows: Sequence[_TableRow],
        trace_columns: Sequence[int],
        column_groups: Sequence[Sequence[int]],
    ) -> bool:
        return all(
            self._token_counter.count(
                self._render_projection(layout, columns=(*trace_columns, *data_columns), rows=rows)
            )
            <= self._settings.chunk_hard_max_tokens
            for data_columns in column_groups
        )

    def _horizontal_table_piece(
        self,
        layout: _TableLayout,
        *,
        rows: Sequence[_TableRow],
        columns: Sequence[int],
        trace_count: int,
        data_columns: Sequence[int],
        partition_index: int,
    ) -> _Piece:
        return _Piece(
            text=self._render_projection(layout, columns=columns, rows=rows),
            start_offset=rows[0].piece.start_offset,
            end_offset=rows[-1].piece.end_offset,
            provenance=self._horizontal_provenance(
                layout,
                rows=rows,
                trace_count=trace_count,
                data_columns=data_columns,
                partition_index=partition_index,
            ),
        )

    @staticmethod
    def _horizontal_provenance(
        layout: _TableLayout,
        *,
        rows: Sequence[_TableRow],
        trace_count: int,
        data_columns: Sequence[int],
        partition_index: int,
    ) -> dict[str, object]:
        return {
            "source_start": rows[0].piece.start_offset,
            "source_end": rows[-1].piece.end_offset,
            "synthetic_table_header": True,
            "horizontal_table_projection": True,
            "table_id": layout.table_id,
            "logical_header_id": layout.logical_header_id,
            "row_range": [rows[0].piece.start_offset, rows[-1].piece.end_offset],
            "column_range": [data_columns[0], data_columns[-1] + 1],
            "trace_column_range": [0, trace_count],
            "partition_index": partition_index,
            "source_spans": [
                {"start": row.piece.start_offset, "end": row.piece.end_offset} for row in rows
            ],
        }

    def _split_oversized_table_row(
        self,
        *,
        header: str,
        row: _Piece,
        provenance: dict[str, object] | None = None,
    ) -> tuple[_Piece, ...]:
        """Keep schema on every fragment of a row or cell larger than the cap."""

        return self._table_row_fragmenter.split(
            header=header,
            row=row,
            provenance=provenance,
        )

    @staticmethod
    def _table_piece(
        header: str,
        rows: Sequence[_Piece],
        *,
        oversized_table_row_fragment: bool = False,
        extra_provenance: dict[str, object] | None = None,
    ) -> _Piece:
        return _Piece(
            text="\n".join((header, *(row.text.rstrip("\n") for row in rows))),
            start_offset=rows[0].start_offset,
            end_offset=rows[-1].end_offset,
            provenance={
                **(extra_provenance or {}),
                "source_start": rows[0].start_offset,
                "source_end": rows[-1].end_offset,
                "synthetic_table_header": True,
                "oversized_table_row_fragment": oversized_table_row_fragment,
            },
        )

    def _split_list(self, block: MarkdownBlock) -> tuple[_Piece, ...]:
        items = self._top_level_list_items(block.text, block.start_offset)
        if not items:
            return self._split_source(
                block.text, block.start_offset, (_LINE_BREAK, _WHITESPACE_BREAK)
            )
        pieces = self._pack_units(items, (_LINE_BREAK, _WHITESPACE_BREAK))
        return tuple(
            piece
            if _LIST_ITEM.match(piece.text)
            else _Piece(
                text=piece.text,
                start_offset=piece.start_offset,
                end_offset=piece.end_offset,
                provenance={
                    **piece.provenance,
                    "oversized_list_item_fragment": True,
                },
            )
            for piece in pieces
        )

    def _split_source(
        self,
        text: str,
        start_offset: int,
        separators: Sequence[re.Pattern[str]],
        *,
        hard_limit: int | None = None,
    ) -> tuple[_Piece, ...]:
        limit = hard_limit or self._settings.chunk_hard_max_tokens
        if self._token_counter.count(text) <= limit:
            return (self._source_piece(text, start_offset),)
        if not separators:
            return self._hard_split(text, start_offset, limit)
        units = tuple(
            piece for piece in self._split_units(text, start_offset, separators[0]) if piece.text
        )
        return (
            self._split_source(text, start_offset, separators[1:], hard_limit=limit)
            if len(units) <= 1
            else self._pack_units(units, separators[1:], hard_limit=limit)
        )

    def _pack_units(
        self,
        units: Sequence[_Piece],
        fallback_separators: Sequence[re.Pattern[str]],
        *,
        hard_limit: int | None = None,
    ) -> tuple[_Piece, ...]:
        limit = hard_limit or self._settings.chunk_hard_max_tokens
        result: list[_Piece] = []
        current: list[_Piece] = []
        for unit in units:
            if self._token_counter.count(unit.text) > limit:
                if current:
                    result.append(self._merge_source_pieces(current))
                    current = []
                result.extend(
                    self._split_source(
                        unit.text, unit.start_offset, fallback_separators, hard_limit=limit
                    )
                )
                continue
            candidate = self._merge_source_pieces((*current, unit))
            if current and self._token_counter.count(candidate.text) > limit:
                result.append(self._merge_source_pieces(current))
                current = [unit]
            else:
                current.append(unit)
        if current:
            result.append(self._merge_source_pieces(current))
        return tuple(result)

    def _hard_split(self, text: str, start_offset: int, limit: int) -> tuple[_Piece, ...]:
        pieces: list[_Piece] = []
        cursor = 0
        while cursor < len(text):
            end, best_end = cursor + 1, cursor
            while end <= len(text) and self._token_counter.count(text[cursor:end]) <= limit:
                best_end, end = end, end + 1
            if best_end == cursor:
                best_end = end
            boundary = max(
                text.rfind(" ", cursor, best_end + 1), text.rfind("\n", cursor, best_end + 1)
            )
            if boundary > cursor:
                best_end = boundary + 1
            piece = self._source_piece(text[cursor:best_end], start_offset + cursor)
            if piece.text:
                pieces.append(piece)
            cursor = best_end
        return tuple(pieces)

    @staticmethod
    def _split_units(text: str, start_offset: int, separator: re.Pattern[str]) -> Iterable[_Piece]:
        cursor = 0
        for match in separator.finditer(text):
            end = match.end()
            if end > cursor:
                yield MarkdownStructureChunker._source_piece(
                    text[cursor:end], start_offset + cursor
                )
            cursor = end
        if cursor < len(text):
            yield MarkdownStructureChunker._source_piece(text[cursor:], start_offset + cursor)

    @staticmethod
    def _line_pieces(text: str, start_offset: int) -> Iterable[_Piece]:
        cursor = 0
        for line in text.splitlines(keepends=True):
            yield MarkdownStructureChunker._source_piece(line, start_offset + cursor)
            cursor += len(line)

    @staticmethod
    def _top_level_list_items(text: str, start_offset: int) -> tuple[_Piece, ...]:
        matches = list(_LIST_ITEM.finditer(text))
        if not matches:
            return ()
        indent = matches[0].group("indent")
        starts = [match.start() for match in matches if match.group("indent") == indent]
        return tuple(
            MarkdownStructureChunker._source_piece(text[start:end], start_offset + start)
            for start, end in zip(starts, (*starts[1:], len(text)), strict=True)
        )

    @staticmethod
    def _is_table_delimiter(text: str) -> bool:
        cells = text.strip().strip("|").split("|")
        return bool(cells) and all(re.fullmatch(r"\s*:?-{3,}:?\s*", cell) for cell in cells)

    @staticmethod
    def _fenced_parts(block: MarkdownBlock) -> tuple[str, str, str, int] | None:
        lines = block.text.splitlines(keepends=True)
        if len(lines) < 3:
            return None
        opener = lines[0].rstrip("\r\n")
        marker = opener.lstrip()[:3]
        if marker not in {"```", "~~~"}:
            return None
        closer = lines[-1].strip()
        if not closer.startswith(marker):
            return None
        return (
            opener,
            "".join(lines[1:-1]).strip("\r\n"),
            closer,
            block.start_offset + len(lines[0]),
        )

    def _context_prefix(self, previous: MarkdownBlock | None, current: MarkdownBlock) -> str | None:
        if (
            previous is None
            or previous.content_type is not ChunkContentType.PROSE
            or current.content_type not in {ChunkContentType.CODE, ChunkContentType.TABLE}
            or previous.section_id != current.section_id
        ):
            return None
        sentence = previous.text.strip().rsplit("\n", 1)[-1].strip()
        sentence = re.split(r"(?<=[.!?])\s+", sentence)[-1] if sentence else ""
        return (
            sentence
            if sentence
            and self._token_counter.count(sentence)
            <= self._settings.chunk_context_prefix_max_tokens
            else None
        )

    @staticmethod
    def _source_piece(text: str, start_offset: int) -> _Piece:
        left, right = len(text) - len(text.lstrip()), len(text.rstrip())
        return _Piece(
            text=text[left:right],
            start_offset=start_offset + left,
            end_offset=start_offset + right,
            provenance={"source_start": start_offset + left, "source_end": start_offset + right},
        )

    @staticmethod
    def _merge_source_pieces(pieces: Sequence[_Piece]) -> _Piece:
        # Boundaries are preferred rather than discarded: prose keeps paragraph
        # separation and code/list fallbacks remain readable after a merge.
        return _Piece(
            text="\n\n".join(piece.text for piece in pieces),
            start_offset=pieces[0].start_offset,
            end_offset=pieces[-1].end_offset,
            provenance={
                "source_start": pieces[0].start_offset,
                "source_end": pieces[-1].end_offset,
                "merged_source_pieces": len(pieces),
            },
        )

    @staticmethod
    def _strategy_for(content_type: ChunkContentType) -> str:
        return f"markdown-{content_type.value}-v1"
