"""Domain entities for retrieval (framework-free)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VectorPoint:
    """A stored point (used for local dev seeding)."""

    id: str
    vector: list[float]
    payload: dict


@dataclass
class ScoredChunk:
    """A search hit: a chunk with its similarity score."""

    id: str
    score: float
    payload: dict


@dataclass
class RetrievedPassage:
    """A packed passage returned by /v1/retrieve."""

    chunk_id: str
    doc_id: str | None
    kb_id: str | None
    score: float
    text: str
    heading_path: list[str]
    source_uri: str | None = None
    doc_title: str | None = None
    ordinal: int | None = None
    token_count: int | None = None
    neighbor_chunk_ids: list[str] = field(default_factory=list)
    neighbor_texts: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    score_provenance: dict = field(default_factory=dict)
