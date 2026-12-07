"""Book-specific headings and numbered sentences with immutable source spans."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from packages.modules.ingestion.domain.chunking import NormalizedText
from packages.modules.ingestion.domain.semantic import BookSourceMap, SourceHeading, SourceUnit
from packages.modules.ingestion.services.chunking.block_parser import MarkdownBlockParser
from packages.modules.ingestion.services.chunking.section_tree import SectionTreeBuilder
from packages.modules.ingestion.services.chunking.token_counter import RegexTokenCounter

BOOK_NAME = "Mang-truyen-thong-cong-nghiep.md"
BOOK_PROFILE = "industrial_networks_llm_v1"
_PAGE = re.compile(r"<!--\s*page\s+(\d+)\s*-->", re.IGNORECASE)
_PAGE_GAP = re.compile(r"\s*<!--\s*page\s+\d+\s*-->\s*", re.IGNORECASE)
_NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+)+)\.?\s+")
_CHAPTER = re.compile(r"^(?:Chương|Chapter)\s+\d+\b", re.IGNORECASE)
_SPECIAL_PROSE = re.compile(
    r"(?P<math>^[ \t]*\$\$[^\n]*\$\$[ \t]*(?:\n|$)"
    r"|^[ \t]*\$\$[^\n]*\n.*?^[ \t]*\$\$[ \t]*(?:\n|$)"
    r"|^[ \t]*\\\[.*?\\\][ \t]*(?:\n|$))"
    r"|(?P<figure>^[ \t]*!\[[^\]]*\]\([^\n]*\)[^\n]*(?:\n|$)"
    r"|^[ \t]*[*_]*(?:Hình|Figure)\s+\d[^\n]*(?:\n|$))",
    re.MULTILINE | re.DOTALL,
)
_INLINE = re.compile(r"`+[^`\n]+`+|\$[^$\n]+\$|https?://[^\s)>]+|\]\([^\n]*?\)")
_ABBREVIATION = re.compile(
    r"\b(?:PGS\.TS\.|PGS\.|TS\.|ThS\.|GS\.|TP\.|v\.v\.|v\.d\.|e\.g\.|i\.e\.)",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r'[.!?]+["”’\)\]]*(?=\s|$)|\n[ \t]*\n')


def validate_short_summary(value: str) -> str:
    if not value.strip():
        raise ValueError("summary is blank")
    parsed = BookSourceParser().parse(NormalizedText(text=value))
    if not 1 <= len(parsed.units) <= 2 or any(unit.kind != "prose" for unit in parsed.units):
        raise ValueError("summary must be 1-2 plain sentences")
    return value.strip()


def resolve_processing_profile(
    source_path: Path, requested: str, *, data_root: Path | None = None
) -> str:
    if requested not in {"auto", "default", BOOK_PROFILE}:
        raise ValueError("Unknown processing profile")
    root = data_root if data_root is not None else Path(__file__).resolve().parents[5] / "data"
    is_book = source_path.resolve() == (root / BOOK_NAME).resolve()
    if requested == BOOK_PROFILE and not is_book:
        raise ValueError(f"{BOOK_PROFILE} is only available for {BOOK_NAME} in data root")
    return BOOK_PROFILE if is_book and requested != "default" else "default"


def book_heading_levels(
    headings: Sequence[tuple[int, int, str]],
) -> tuple[tuple[int, int, str], ...]:
    """Recover numerical depth without interpreting a TOC row as a heading."""
    result = []
    numbered_level = 0
    in_chapter = False
    for start, markdown_level, title in headings:
        if _CHAPTER.match(title):
            level, numbered_level, in_chapter = 1, 1, True
        elif (number := _NUMBERED_HEADING.match(title)) and in_chapter:
            level = len(number.group(1).split("."))
            numbered_level = level
        elif in_chapter:
            level = numbered_level + 1
        else:
            level = markdown_level
        result.append((start, level, title))
    return tuple(result)


@dataclass(frozen=True)
class _Region:
    kind: str
    start: int
    end: int
    path: tuple[str, ...]


class BookSourceParser:
    def __init__(self) -> None:
        self._tree_builder = SectionTreeBuilder(heading_resolver=book_heading_levels)
        self._blocks = MarkdownBlockParser(token_counter=RegexTokenCounter())

    def parse(self, document: NormalizedText) -> BookSourceMap:
        source = document.text
        tree = self._tree_builder.build(document, ())
        markers = tuple((match.start(), int(match.group(1))) for match in _PAGE.finditer(source))
        marker_offsets = tuple(item[0] for item in markers)
        regions: list[_Region] = []
        for block in self._blocks.parse(source, tree):
            if _PAGE.fullmatch(block.text.strip()):
                continue
            kind = block.content_type.value
            if kind == "prose":
                cursor = 0
                for match in _SPECIAL_PROSE.finditer(block.text):
                    self._add_region(
                        regions, source, "prose", block.start_offset + cursor,
                        block.start_offset + match.start(), block.section_path,
                    )
                    self._add_region(
                        regions, source, match.lastgroup or "other",
                        block.start_offset + match.start(), block.start_offset + match.end(),
                        block.section_path,
                    )
                    cursor = match.end()
                self._add_region(
                    regions, source, "prose", block.start_offset + cursor,
                    block.end_offset, block.section_path,
                )
            else:
                if kind == "other" and re.search(
                    r"\b(?:illustration|depicts|diagram|image)\b", block.text, re.IGNORECASE
                ):
                    kind = "figure"
                self._add_region(
                    regions, source, kind, block.start_offset, block.end_offset, block.section_path
                )

        units: list[SourceUnit] = []
        sentence_id = 0
        paragraph_id = 0
        for region in regions:
            paragraph_id += 1
            spans = (
                self._sentence_spans(source, region.start, region.end)
                if region.kind == "prose" else ((region.start, region.end, 0),)
            )
            paragraph_delta = 0
            for start, end, paragraph_delta in spans:
                if region.kind == "prose":
                    sentence_id += 1
                units.append(SourceUnit(
                    unit_id=len(units) + 1,
                    kind=region.kind,
                    text=source[start:end],
                    start_offset=start,
                    end_offset=end,
                    sentence_id=sentence_id if region.kind == "prose" else None,
                    paragraph_id=paragraph_id + paragraph_delta,
                    pages=self._pages(start, end, markers, marker_offsets),
                    heading_path=region.path,
                ))
            paragraph_id += paragraph_delta
        return BookSourceMap(
            source_hash=sha256(source.encode("utf-8")).hexdigest(),
            units=tuple(units),
            headings=tuple(SourceHeading(
                title=node.title, heading_path=node.heading_path,
                start_offset=node.source_start or 0, end_offset=node.source_end or len(source),
            ) for node in tree.iter_sections()),
        )

    @staticmethod
    def _add_region(regions, source, kind, start, end, path):
        while start < end and source[start].isspace():
            start += 1
        while end > start and source[end - 1].isspace():
            end -= 1
        if start == end:
            return
        if regions and regions[-1].kind == kind and regions[-1].path == path:
            previous = regions[-1]
            gap = source[previous.end:start]
            page_continuation = kind == "prose" and _PAGE.search(gap) and not _PAGE.sub("", gap).strip()
            if page_continuation or (kind == "figure" and not gap.strip()):
                regions[-1] = _Region(kind, previous.start, end, path)
                return
        regions.append(_Region(kind, start, end, path))

    @staticmethod
    def _sentence_spans(source, start, end):
        text = source[start:end]
        masked = _PAGE_GAP.sub(lambda m: " " * len(m.group()), text)
        for pattern in (_INLINE, _ABBREVIATION):
            masked = pattern.sub(
                lambda m: re.sub(r"[.!?]", "x", m.group()), masked
            )
        masked = re.sub(r"(?<=\d)\.(?=\d)", "x", masked)
        cursor = 0
        paragraph = 0
        for match in _SENTENCE_END.finditer(masked):
            stop = match.start() if match.group().startswith("\n") else match.end()
            span = BookSourceParser._trim_span(masked, cursor, stop)
            if span is not None:
                yield start + span[0], start + span[1], paragraph
            if match.group().startswith("\n"):
                paragraph += 1
            cursor = match.end()
        span = BookSourceParser._trim_span(masked, cursor, len(masked))
        if span is not None:
            yield start + span[0], start + span[1], paragraph

    @staticmethod
    def _trim_span(masked, start, end):
        while start < end and masked[start].isspace():
            start += 1
        while end > start and masked[end - 1].isspace():
            end -= 1
        return (start, end) if start < end else None

    @staticmethod
    def _pages(start, end, markers, offsets):
        current = bisect_right(offsets, start) - 1
        first = current if current >= 0 else bisect_right(offsets, start)
        last = bisect_right(offsets, end - 1)
        return tuple(dict.fromkeys(page for _, page in markers[first:last]))
