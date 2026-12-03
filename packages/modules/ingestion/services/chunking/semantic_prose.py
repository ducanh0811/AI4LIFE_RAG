"""Selective, bounded semantic splitting for long Markdown prose blocks."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter

from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.domain.chunking import MarkdownBlock
from packages.modules.ingestion.services.chunking.token_counter import TokenCounter
from packages.modules.ingestion.services.encoding.dense import DenseEncoder

_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n+")


@dataclass(frozen=True)
class SemanticPiece:
    """A source-addressable prose result selected from paragraph boundaries."""

    text: str
    start_offset: int
    end_offset: int
    provenance: dict[str, object]


@dataclass(frozen=True)
class SemanticSplitResult:
    """A successful semantic result or a deterministic fallback reason."""

    pieces: tuple[SemanticPiece, ...] | None
    reason: str | None
    paragraph_count: int
    vector_count: int
    batch_count: int
    elapsed_ms: int


@dataclass(frozen=True)
class _Paragraph:
    text: str
    start_offset: int
    end_offset: int
    token_count: int


class SemanticProseChunker:
    """Embed only eligible prose paragraphs, with a per-job failure circuit breaker."""

    def __init__(
        self,
        *,
        dense_encoder: DenseEncoder | None,
        token_counter: TokenCounter,
        settings: Settings,
    ) -> None:
        self._dense_encoder = dense_encoder
        self._token_counter = token_counter
        self._settings = settings
        self._circuit_open = False

    def split(self, block: MarkdownBlock) -> SemanticSplitResult:
        started_at = perf_counter()
        paragraphs = self._paragraphs(block)
        if not self._settings.chunk_semantic_enabled:
            return self._fallback("disabled", paragraphs, started_at)
        if self._dense_encoder is None:
            return self._fallback("encoder_unavailable", paragraphs, started_at)
        if self._circuit_open:
            return self._fallback("circuit_open", paragraphs, started_at)
        if block.token_count < self._settings.chunk_semantic_min_tokens:
            return self._fallback("below_min_tokens", paragraphs, started_at)
        if len(paragraphs) < self._settings.chunk_semantic_min_paragraphs:
            return self._fallback("below_min_paragraphs", paragraphs, started_at)

        try:
            distances, vector_count, batch_count = self._adjacent_distances(paragraphs)
            pieces = self._merge(block, paragraphs, distances)
            reason = self._invalid_reason(pieces)
            if reason is not None:
                return self._fallback(
                    reason,
                    paragraphs,
                    started_at,
                    vector_count=vector_count,
                    batch_count=batch_count,
                )
            return SemanticSplitResult(
                pieces=pieces,
                reason=None,
                paragraph_count=len(paragraphs),
                vector_count=vector_count,
                batch_count=batch_count,
                elapsed_ms=self._elapsed_ms(started_at),
            )
        except Exception:
            # The request timeout belongs to EmbeddingService. Once it or the
            # encoder fails, avoid repeatedly calling the unavailable service
            # for the rest of this job and use the deterministic fallback.
            self._circuit_open = True
            return self._fallback("embedding_error", paragraphs, started_at)

    def _paragraphs(self, block: MarkdownBlock) -> tuple[_Paragraph, ...]:
        paragraphs: list[_Paragraph] = []
        cursor = 0
        for match in _PARAGRAPH_BREAK.finditer(block.text):
            paragraphs.extend(self._paragraph_from_span(block, cursor, match.start()))
            cursor = match.end()
        paragraphs.extend(self._paragraph_from_span(block, cursor, len(block.text)))
        return tuple(paragraphs)

    def _paragraph_from_span(
        self, block: MarkdownBlock, start: int, end: int
    ) -> tuple[_Paragraph, ...]:
        raw = block.text[start:end]
        left = len(raw) - len(raw.lstrip())
        right = len(raw.rstrip())
        text = raw[left:right]
        if not text:
            return ()
        absolute_start = block.start_offset + start + left
        return (
            _Paragraph(
                text=text,
                start_offset=absolute_start,
                end_offset=block.start_offset + start + right,
                token_count=self._token_counter.count(text),
            ),
        )

    def _adjacent_distances(
        self, paragraphs: Sequence[_Paragraph]
    ) -> tuple[tuple[float, ...], int, int]:
        """Keep only one embedding batch and its previous neighbor in memory."""

        distances: list[float] = []
        batch: list[_Paragraph] = []
        batch_tokens = 0
        batch_count = 0
        vector_count = 0
        previous: tuple[float, ...] | None = None
        for paragraph in paragraphs:
            if paragraph.token_count > self._settings.chunk_semantic_max_payload_tokens:
                raise ValueError("paragraph exceeds semantic payload limit")
            over_item_limit = len(batch) >= self._settings.chunk_semantic_batch_size
            over_token_limit = (
                bool(batch)
                and batch_tokens + paragraph.token_count
                > self._settings.chunk_semantic_max_payload_tokens
            )
            if over_item_limit or over_token_limit:
                previous = self._append_distances(distances, previous, self._encode_batch(batch))
                vector_count += len(batch)
                batch_count += 1
                batch, batch_tokens = [], 0
            batch.append(paragraph)
            batch_tokens += paragraph.token_count
        if batch:
            previous = self._append_distances(distances, previous, self._encode_batch(batch))
            vector_count += len(batch)
            batch_count += 1
        return tuple(distances), vector_count, batch_count

    def _encode_batch(self, paragraphs: Sequence[_Paragraph]) -> tuple[tuple[float, ...], ...]:
        assert self._dense_encoder is not None
        vectors = self._dense_encoder.encode_many(tuple(paragraph.text for paragraph in paragraphs))
        if len(vectors) != len(paragraphs):
            raise ValueError("semantic encoder returned a mismatched vector count")
        return vectors

    @staticmethod
    def _append_distances(
        distances: list[float],
        previous: tuple[float, ...] | None,
        vectors: Sequence[Sequence[float]],
    ) -> tuple[float, ...] | None:
        for vector in vectors:
            if previous is None:
                previous = tuple(vector)
                continue
            left_norm = math.sqrt(sum(value * value for value in previous))
            right_norm = math.sqrt(sum(value * value for value in vector))
            if left_norm == 0 or right_norm == 0:
                raise ValueError("semantic encoder returned a zero-norm vector")
            cosine = sum(a * b for a, b in zip(previous, vector, strict=True)) / (
                left_norm * right_norm
            )
            distances.append(1.0 - max(-1.0, min(1.0, cosine)))
            previous = tuple(vector)
        return previous

    def _merge(
        self,
        block: MarkdownBlock,
        paragraphs: Sequence[_Paragraph],
        distances: Sequence[float],
    ) -> tuple[SemanticPiece, ...]:
        threshold = self._percentile(distances, self._settings.chunk_semantic_distance_percentile)
        groups: list[list[_Paragraph]] = []
        current: list[_Paragraph] = []
        current_tokens = 0
        for index, paragraph in enumerate(paragraphs):
            boundary_before = index > 0 and distances[index - 1] > threshold
            should_close = bool(current) and (
                (boundary_before and current_tokens >= self._settings.chunk_min_tokens)
                or current_tokens >= self._settings.chunk_soft_max_tokens
            )
            if should_close:
                groups.append(current)
                current, current_tokens = [], 0
            current.append(paragraph)
            current_tokens += paragraph.token_count
        if current:
            groups.append(current)
        return tuple(self._piece_from_group(block, group, threshold) for group in groups)

    def _piece_from_group(
        self, block: MarkdownBlock, group: Sequence[_Paragraph], threshold: float
    ) -> SemanticPiece:
        start, end = group[0].start_offset, group[-1].end_offset
        relative_start, relative_end = start - block.start_offset, end - block.start_offset
        return SemanticPiece(
            text=block.text[relative_start:relative_end],
            start_offset=start,
            end_offset=end,
            provenance={
                "source_start": start,
                "source_end": end,
                "semantic_paragraph_count": len(group),
                "semantic_distance_threshold": threshold,
            },
        )

    def _invalid_reason(self, pieces: Sequence[SemanticPiece]) -> str | None:
        if not pieces or any(not piece.text.strip() for piece in pieces):
            return "invalid_empty_output"
        if any(
            self._token_counter.count(piece.text) > self._settings.chunk_hard_max_tokens
            for piece in pieces
        ):
            return "invalid_hard_max"
        tiny_count = sum(
            self._token_counter.count(piece.text) < self._settings.chunk_min_tokens
            for piece in pieces
        )
        if tiny_count / len(pieces) > self._settings.chunk_max_tiny_ratio:
            return "invalid_tiny_ratio"
        return None

    def _fallback(
        self,
        reason: str,
        paragraphs: Sequence[_Paragraph],
        started_at: float,
        *,
        vector_count: int = 0,
        batch_count: int = 0,
    ) -> SemanticSplitResult:
        return SemanticSplitResult(
            pieces=None,
            reason=reason,
            paragraph_count=len(paragraphs),
            vector_count=vector_count,
            batch_count=batch_count,
            elapsed_ms=self._elapsed_ms(started_at),
        )

    @staticmethod
    def _percentile(values: Sequence[float], percentile: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        position = (len(ordered) - 1) * (percentile / 100)
        lower, upper = math.floor(position), math.ceil(position)
        if lower == upper:
            return ordered[lower]
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    @staticmethod
    def _elapsed_ms(started_at: float) -> int:
        return round((perf_counter() - started_at) * 1000)
