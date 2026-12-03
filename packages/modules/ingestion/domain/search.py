"""Search-ready contracts derived from the structural chunking output."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SearchDocument:
    """One flat document ready for a later dense and BM25 indexing worker.

    ``source_text`` remains the body extracted by the chunker. ``search_text``
    adds the section path so a section can be retrieved using its title or
    context without mutating the original body.
    """

    id: str
    source_text: str
    search_text: str
    metadata: dict[str, object]

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-safe projection for tests, events, and adapters."""
        return {
            "id": self.id,
            "source_text": self.source_text,
            "search_text": self.search_text,
            "metadata": self.metadata,
        }
