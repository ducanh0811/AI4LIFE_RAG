"""A source-span preserving Markdown token AST for the chunking pipeline.

The Markdown block router uses this parser as the source of truth for headings
and protected block provenance.  It does not infer an original file format.
"""

from __future__ import annotations

from dataclasses import dataclass

from markdown_it import MarkdownIt


@dataclass(frozen=True, slots=True)
class MarkdownAstToken:
    """A Markdown-it token with an optional half-open source character span."""

    type: str
    tag: str
    nesting: int
    level: int
    markup: str
    info: str
    content: str
    source_start: int | None
    source_end: int | None


@dataclass(frozen=True, slots=True)
class MarkdownAstDocument:
    """Token AST and its original Markdown source.

    A token's span is half-open: ``source[source_start:source_end]``. Inline
    tokens do not carry a line map in markdown-it-py and therefore have no
    independent span; their enclosing block token is the provenance boundary.
    """

    source: str
    tokens: tuple[MarkdownAstToken, ...]


class MarkdownAstParser:
    """Parse CommonMark plus GFM-style tables without classifying source files."""

    def __init__(self) -> None:
        self._parser = MarkdownIt("commonmark").enable("table")

    def parse(self, source: str) -> MarkdownAstDocument:
        line_offsets = _line_offsets(source)
        tokens: list[MarkdownAstToken] = []
        for token in self._parser.parse(source):
            source_start, source_end = _source_span(token.map, line_offsets, len(source))
            tokens.append(
                MarkdownAstToken(
                    type=token.type,
                    tag=token.tag,
                    nesting=token.nesting,
                    level=token.level,
                    markup=token.markup,
                    info=token.info,
                    content=token.content,
                    source_start=source_start,
                    source_end=source_end,
                )
            )
        return MarkdownAstDocument(source=source, tokens=tuple(tokens))


def _line_offsets(source: str) -> tuple[int, ...]:
    """Return the character offset for every source line plus the EOF offset."""

    offsets = [0]
    for index, character in enumerate(source):
        if character == "\n":
            offsets.append(index + 1)
    if offsets[-1] != len(source):
        offsets.append(len(source))
    return tuple(offsets)


def _source_span(
    line_map: list[int] | None, line_offsets: tuple[int, ...], source_length: int
) -> tuple[int | None, int | None]:
    if line_map is None:
        return None, None

    start_line, end_line = line_map
    start = line_offsets[min(start_line, len(line_offsets) - 1)]
    end = line_offsets[min(end_line, len(line_offsets) - 1)]
    return start, min(end, source_length)
