"""Select a chunking strategy from normalized-text format.

The router deliberately owns selection so future document-specific strategies
(HTML, table-aware PDF, transcript, and so on) do not leak into consumers.
"""

from __future__ import annotations

from typing import Protocol

from packages.modules.ingestion.domain.chunking import (
    ChunkingResult,
    NormalizedText,
    NormalizedTextFormat,
)
from packages.modules.ingestion.services.chunking.markdown_structure_chunker import (
    MarkdownStructureChunker,
)
from packages.modules.ingestion.services.chunking.token_counter import TokenCounter
from packages.modules.ingestion.services.encoding.dense import DenseEncoder


class ChunkingStrategy(Protocol):
    name: str

    def chunk(self, document: NormalizedText) -> ChunkingResult: ...


class ChunkingRouter:
    """Current phase: route only Normalize's Markdown representation."""

    def __init__(
        self,
        markdown_chunker: ChunkingStrategy | None = None,
        *,
        token_counter: TokenCounter | None = None,
        dense_encoder: DenseEncoder | None = None,
    ) -> None:
        self._strategies: dict[NormalizedTextFormat, ChunkingStrategy] = {
            NormalizedTextFormat.MARKDOWN: markdown_chunker
            or MarkdownStructureChunker(
                token_counter=token_counter,
                dense_encoder=dense_encoder,
            ),
        }

    def chunk(self, document: NormalizedText) -> ChunkingResult:
        try:
            strategy = self._strategies[document.normalized_format]
        except KeyError as exc:
            raise ValueError(
                f"No chunking strategy is registered for {document.normalized_format!r}"
            ) from exc
        return strategy.chunk(document)
