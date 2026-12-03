"""Global validation and safe normalization for routed Markdown chunks."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from packages.logging import get_logger
from packages.modules.ingestion.core.config import Settings, get_settings
from packages.modules.ingestion.domain.chunking import (
    NormalizedText,
    TextChunk,
    deterministic_chunk_id,
)
from packages.modules.ingestion.services.chunking.token_counter import TokenCounter

_CONTENT_TYPES = frozenset({"prose", "code", "table", "list", "other"})
_HEADING_ONLY = re.compile(r"^\s{0,3}#{1,6}(?:\s|$).*$", re.MULTILINE)

logger = get_logger(__name__)


class ChunkValidator:
    """Enforce indexer-safety invariants without judging Markdown quality."""

    def __init__(
        self,
        *,
        token_counter: TokenCounter,
        settings: Settings | None = None,
    ) -> None:
        self._token_counter = token_counter
        self._settings = settings or get_settings()

    def normalize_routed(
        self, document: NormalizedText, chunks: Sequence[TextChunk]
    ) -> tuple[TextChunk, ...]:
        """Validate router output, merge safe tiny prose, then reindex metadata."""

        routed = tuple(chunks)
        self._validate_routed(document, routed)
        merged, tiny_merged, tiny_unmerged = self._merge_tiny_prose(document, routed)
        normalized = self._reindex(document, merged)
        self._validate_routed(document, normalized)
        self._log_normalized(routed, normalized, tiny_merged, tiny_unmerged)
        return normalized

    def validate_attached(self, chunks: Sequence[TextChunk]) -> None:
        """Verify metadata added by ``SectionTreeBuilder`` without mutating it."""

        attached = tuple(chunks)
        seen_ids: set[str] = set()
        for expected_ordinal, chunk in enumerate(attached):
            if chunk.ordinal != expected_ordinal:
                self._fail("attached_ordinal_not_contiguous", chunk_count=len(attached))
            if chunk.id in seen_ids:
                self._fail("attached_duplicate_chunk_id", chunk_count=len(attached))
            seen_ids.add(chunk.id)
            if not chunk.parent_section_id:
                self._fail("missing_parent_section_id", chunk_count=len(attached))
            if chunk.metadata.get("section_id") != chunk.parent_section_id:
                self._fail("section_id_mismatch", chunk_count=len(attached))
            section_path = chunk.metadata.get("section_path")
            if section_path != list(chunk.heading_path):
                self._fail("section_path_mismatch", chunk_count=len(attached))

        logger.info(
            "chunking.validation.attached",
            chunk_count=len(attached),
            invariant_violations=0,
        )

    def _validate_routed(self, document: NormalizedText, chunks: Sequence[TextChunk]) -> None:
        previous_end = -1
        previous_horizontal: dict[str, object] | None = None
        seen_ids: set[str] = set()
        for expected_ordinal, chunk in enumerate(chunks):
            if chunk.ordinal != expected_ordinal:
                self._fail("routed_ordinal_not_contiguous", chunk_count=len(chunks))
            if chunk.id in seen_ids:
                self._fail("routed_duplicate_chunk_id", chunk_count=len(chunks))
            seen_ids.add(chunk.id)
            if not chunk.text.strip():
                self._fail("empty_chunk", chunk_count=len(chunks))
            if self._is_heading_only(chunk.text):
                self._fail("heading_only_chunk", chunk_count=len(chunks))
            if not 0 <= chunk.start_offset < chunk.end_offset <= len(document.text):
                self._fail("invalid_source_bounds", chunk_count=len(chunks))
            horizontal = self._horizontal_projection(chunk, len(chunks))
            if chunk.start_offset < previous_end:
                if not self._is_adjacent_horizontal_projection(horizontal, previous_horizontal):
                    self._fail("source_order_overlap", chunk_count=len(chunks))
            previous_end = max(previous_end, chunk.end_offset)
            previous_horizontal = horizontal
            if chunk.content_type not in _CONTENT_TYPES:
                self._fail("unknown_content_type", chunk_count=len(chunks))
            if not chunk.strategy or not isinstance(chunk.provenance, dict):
                self._fail("missing_chunk_metadata", chunk_count=len(chunks))
            if not isinstance(chunk.heading_path, tuple):
                self._fail("invalid_heading_path", chunk_count=len(chunks))
            token_count = self._token_counter.count(chunk.text)
            if chunk.token_count != token_count:
                self._fail("token_count_mismatch", chunk_count=len(chunks))
            if token_count > self._settings.chunk_hard_max_tokens:
                self._fail("hard_max_exceeded", chunk_count=len(chunks))

    @staticmethod
    def _is_adjacent_horizontal_projection(
        current: dict[str, object] | None, previous: dict[str, object] | None
    ) -> bool:
        """Allow only same-row projections of one table to share an envelope."""

        return bool(
            current
            and previous
            and current["table_id"] == previous["table_id"]
            and current["row_range"] == previous["row_range"]
            and (
                current["partition_index"] > previous["partition_index"]
                or (
                    current["partition_index"] == previous["partition_index"]
                    and current["source_start"] >= previous["source_end"]
                )
            )
        )

    def _horizontal_projection(
        self, chunk: TextChunk, chunk_count: int
    ) -> dict[str, object] | None:
        if not chunk.provenance.get("horizontal_table_projection"):
            return None
        if chunk.content_type != "table":
            self._fail("invalid_horizontal_table_projection", chunk_count=chunk_count)
        table_id = chunk.provenance.get("table_id")
        row_range = chunk.provenance.get("row_range")
        column_range = chunk.provenance.get("column_range")
        trace_column_range = chunk.provenance.get("trace_column_range")
        partition_index = chunk.provenance.get("partition_index")
        source_spans = chunk.provenance.get("source_spans")
        if (
            not isinstance(table_id, str)
            or not self._is_ordered_range(row_range)
            or not self._is_ordered_range(column_range)
            or not self._is_ordered_range(trace_column_range)
            or not isinstance(partition_index, int)
            or not isinstance(source_spans, list)
            or not source_spans
            or any(not self._is_source_span(span) for span in source_spans)
        ):
            self._fail("invalid_horizontal_table_projection", chunk_count=chunk_count)
        return {
            "table_id": table_id,
            "row_range": row_range,
            "partition_index": partition_index,
            "source_start": chunk.start_offset,
            "source_end": chunk.end_offset,
        }

    @staticmethod
    def _is_ordered_range(value: object) -> bool:
        return (
            isinstance(value, list)
            and len(value) == 2
            and all(isinstance(item, int) for item in value)
            and value[0] < value[1]
        )

    @staticmethod
    def _is_source_span(value: object) -> bool:
        return (
            isinstance(value, dict)
            and isinstance(value.get("start"), int)
            and isinstance(value.get("end"), int)
            and value["start"] < value["end"]
        )

    def _merge_tiny_prose(
        self, document: NormalizedText, chunks: Sequence[TextChunk]
    ) -> tuple[list[TextChunk], int, Counter[str]]:
        result: list[TextChunk] = []
        tiny_merged = 0
        tiny_unmerged: Counter[str] = Counter()
        index = 0
        while index < len(chunks):
            current = chunks[index]
            if not self._is_tiny(current):
                result.append(current)
                index += 1
                continue

            if result and self._can_merge(document, result[-1], current):
                result[-1] = self._merge(document, result[-1], current)
                tiny_merged += 1
                index += 1
                continue
            if index + 1 < len(chunks) and self._can_merge(document, current, chunks[index + 1]):
                result.append(self._merge(document, current, chunks[index + 1]))
                tiny_merged += 1
                index += 2
                continue

            reason = (
                "protected_block" if current.content_type != "prose" else "no_compatible_neighbor"
            )
            result.append(self._with_validation_provenance(current, tiny_unmerged_reason=reason))
            tiny_unmerged[reason] += 1
            index += 1
        return result, tiny_merged, tiny_unmerged

    def _can_merge(self, document: NormalizedText, left: TextChunk, right: TextChunk) -> bool:
        if left.content_type != "prose" or right.content_type != "prose":
            return False
        if left.heading_path != right.heading_path or left.strategy != right.strategy:
            return False
        gap = document.text[left.end_offset : right.start_offset]
        if gap and not gap.isspace():
            return False
        merged_text = document.text[left.start_offset : right.end_offset].strip()
        return self._token_counter.count(merged_text) <= self._settings.chunk_hard_max_tokens

    def _merge(self, document: NormalizedText, left: TextChunk, right: TextChunk) -> TextChunk:
        source = document.text[left.start_offset : right.end_offset]
        text = source.strip()
        start_offset = left.start_offset + len(source) - len(source.lstrip())
        end_offset = start_offset + len(text)
        return replace(
            left,
            text=text,
            start_offset=start_offset,
            end_offset=end_offset,
            context_prefix=None,
            provenance={
                **left.provenance,
                "merged_source_pieces": int(left.provenance.get("merged_source_pieces", 1))
                + int(right.provenance.get("merged_source_pieces", 1)),
                "merged_with_neighbor": True,
                "source_start": start_offset,
                "source_end": end_offset,
            },
        )

    def _reindex(
        self, document: NormalizedText, chunks: Sequence[TextChunk]
    ) -> tuple[TextChunk, ...]:
        return tuple(
            replace(
                chunk,
                id=deterministic_chunk_id(
                    document_id=document.document_id,
                    ordinal=ordinal,
                    text=chunk.text,
                ),
                ordinal=ordinal,
                token_count=self._token_counter.count(chunk.text),
                provenance=self._with_validation_provenance(chunk).provenance,
            )
            for ordinal, chunk in enumerate(chunks)
        )

    def _with_validation_provenance(self, chunk: TextChunk, **updates: object) -> TextChunk:
        previous = chunk.provenance.get("global_validation", {})
        details: dict[str, Any] = dict(previous) if isinstance(previous, dict) else {}
        details.update({"normalized": True, **updates})
        return replace(chunk, provenance={**chunk.provenance, "global_validation": details})

    def _is_tiny(self, chunk: TextChunk) -> bool:
        return chunk.token_count < self._settings.chunk_min_tokens

    @staticmethod
    def _is_heading_only(text: str) -> bool:
        lines = [line for line in text.splitlines() if line.strip()]
        return bool(lines) and all(_HEADING_ONLY.fullmatch(line) for line in lines)

    @staticmethod
    def _log_normalized(
        before: Sequence[TextChunk],
        after: Sequence[TextChunk],
        tiny_merged: int,
        tiny_unmerged: Counter[str],
    ) -> None:
        logger.info(
            "chunking.validation.normalized",
            input_chunk_count=len(before),
            output_chunk_count=len(after),
            tiny_merged_count=tiny_merged,
            tiny_unmerged_count=sum(tiny_unmerged.values()),
            tiny_unmerged_reasons=dict(tiny_unmerged),
            invariant_violations=0,
            strategies=dict(Counter(chunk.strategy for chunk in after)),
            content_types=dict(Counter(chunk.content_type for chunk in after)),
        )

    @staticmethod
    def _fail(reason: str, *, chunk_count: int) -> None:
        logger.error(
            "chunking.validation.failed",
            invariant_violation=reason,
            chunk_count=chunk_count,
        )
        raise ValueError(f"chunk validation failed: {reason}")
