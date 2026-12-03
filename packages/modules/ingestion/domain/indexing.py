"""Infrastructure-neutral contracts shared by Qdrant and Neo4j projections."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class IndexedChunk:
    """One encoded chunk with enough topology for retrieval and graph writing."""

    chunk_id: str
    qdrant_point_id: str
    source_text: str
    search_text: str
    dense_vector: tuple[float, ...]
    sparse_text: str
    metadata: dict[str, object]
    parent_chunk_id: str | None
    ancestor_chunk_ids: tuple[str, ...]
    child_chunk_ids: tuple[str, ...]
    previous_chunk_id: str | None
    next_chunk_id: str | None


@dataclass(frozen=True)
class IndexingBundle:
    """All index-ready chunks belonging to one document."""

    document_id: str
    strategy: str
    chunks: tuple[IndexedChunk, ...]
    tenant_id: str = "default"
    kb_id: str = "document_chunks"


@dataclass(frozen=True)
class GraphNode:
    """Database-neutral Neo4j node projection identified by a stable graph ID."""

    id: str
    label: str
    properties: dict[str, object]

    def as_dict(self) -> dict[str, object]:
        return {"id": self.id, "label": self.label, "properties": self.properties}


@dataclass(frozen=True)
class GraphRelationship:
    """A directed graph edge; reverse traversal is delegated to Neo4j."""

    type: str
    source_id: str
    target_id: str
    properties: dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "type": self.type,
            "from": self.source_id,
            "to": self.target_id,
            "properties": self.properties,
        }


@dataclass(frozen=True)
class GraphProjection:
    """Nodes and directed edges ready for a database-specific graph adapter."""

    nodes: tuple[GraphNode, ...]
    relationships: tuple[GraphRelationship, ...]

    def as_dict(self) -> dict[str, list[dict[str, object]]]:
        return {
            "nodes": [node.as_dict() for node in self.nodes],
            "relationships": [relationship.as_dict() for relationship in self.relationships],
        }
