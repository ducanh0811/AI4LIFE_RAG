"""Exact quote grounding with NFC/whitespace normalization and original offsets."""

import re
import unicodedata
from dataclasses import dataclass, field
from hashlib import sha256

from packages.modules.benchmark.domain import BenchmarkCase

PAGE_MARKER = re.compile(r"<!--\s*page\s+(\d+)\s*-->", re.IGNORECASE)


def normalize_with_offsets(text: str):
    characters, starts, ends = [], [], []
    markers = {match.start(): match.end() for match in PAGE_MARKER.finditer(text)}
    cursor = 0
    while cursor < len(text):
        end = markers.get(cursor)
        if end is not None:
            normalized = " "
        else:
            end = cursor + 1
            while end < len(text) and unicodedata.combining(text[end]):
                end += 1
            normalized = unicodedata.normalize("NFC", text[cursor:end])
        for character in normalized:
            if character.isspace():
                if characters and characters[-1] == " ":
                    ends[-1] = end
                    continue
                character = " "
            characters.append(character)
            starts.append(cursor)
            ends.append(end)
        cursor = end
    left = 1 if characters and characters[0] == " " else 0
    right = len(characters) - (1 if characters and characters[-1] == " " else 0)
    return "".join(characters[left:right]), tuple(starts[left:right]), tuple(ends[left:right])


def normalize_text(text: str) -> str:
    return normalize_with_offsets(text)[0]


@dataclass(frozen=True)
class MappedSource:
    text: str = field(repr=False)
    normalized: str = field(repr=False)
    starts: tuple[int, ...] = field(repr=False)
    ends: tuple[int, ...] = field(repr=False)
    page_spans: tuple[tuple[int, int, int], ...]
    sha256: str

    def find(self, text: str, *, page: int | None = None):
        needle = normalize_text(text)
        if not needle:
            return ()
        matches = []
        cursor = 0
        while (position := self.normalized.find(needle, cursor)) >= 0:
            start, end = self.starts[position], self.ends[position + len(needle) - 1]
            if page is None or any(p == page and a <= start < b for p, a, b in self.page_spans):
                matches.append((start, end))
            cursor = position + 1
        return tuple(matches)


@dataclass(frozen=True)
class ResolvedQuote:
    evidence_index: int
    page: int
    spans: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class EvidenceMapping:
    status: str
    quotes: tuple[ResolvedQuote, ...]
    total_quote_count: int
    mapped_quote_count: int
    unmapped_reasons: tuple[str, ...]
    source: MappedSource = field(repr=False)


class EvidenceResolver:
    def __init__(self):
        self._source = None

    def _map_source(self, text):
        if self._source is not None and self._source.text == text:
            return self._source
        normalized, starts, ends = normalize_with_offsets(text)
        markers = tuple(PAGE_MARKER.finditer(text))
        pages = tuple((int(marker.group(1)), marker.end(),
                       markers[index + 1].start() if index + 1 < len(markers) else len(text))
                      for index, marker in enumerate(markers))
        self._source = MappedSource(text, normalized, starts, ends, pages, sha256(text.encode()).hexdigest())
        return self._source

    def resolve(self, case: BenchmarkCase, source: str) -> EvidenceMapping:
        mapped = self._map_source(source)
        if case.type == "unanswerable":
            return EvidenceMapping("unanswerable", (), 0, 0, (), mapped)
        quotes, reasons = [], []
        total_quotes = 0
        figures = 0
        for index, evidence in enumerate(case.evidence):
            if evidence.quote and evidence.quote.strip():
                total_quotes += 1
                spans = mapped.find(evidence.quote, page=evidence.page)
                if spans:
                    quotes.append(ResolvedQuote(index, evidence.page, spans))
                else:
                    reasons.append(f"evidence[{index}]: quote not found on page {evidence.page}")
            if evidence.figure_id:
                figures += 1
                reasons.append(f"evidence[{index}]: unmapped figure {evidence.figure_id}")
        if quotes:
            status = "mapped" if len(quotes) == total_quotes and not figures else "partially_mapped"
        elif total_quotes:
            status = "unmapped"
        else:
            status = "unmapped_figure" if figures else "page_only"
        return EvidenceMapping(status, tuple(quotes), total_quotes, len(quotes), tuple(reasons), mapped)
