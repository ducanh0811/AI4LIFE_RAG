"""Project an indexing bundle into a Neo4j-ready topology without a DB client."""

from __future__ import annotations

import json

from packages.modules.ingestion.domain.indexing import (
    GraphNode,
    GraphProjection,
    GraphRelationship,
    IndexedChunk,
    IndexingBundle,
)


class GraphProjectionBuilder:
    """Create tenant, KB, document, and chunk graph contracts."""

    name = "neo4j-graph-projection-v1"

    def build(self, bundle: IndexingBundle, *, operation_id: str) -> GraphProjection:
        chunks_by_id = self._chunks_by_id(bundle.chunks)
        tenant_node = self._tenant_node(bundle)
        kb_node = self._kb_node(bundle)
        document_node = self._document_node(bundle, operation_id)
        chunk_nodes = tuple(
            self._chunk_node(bundle, chunk, operation_id) for chunk in bundle.chunks
        )

        relationships: list[GraphRelationship] = [
            GraphRelationship(
                type="HAS_KB",
                source_id=tenant_node.id,
                target_id=kb_node.id,
            ),
            GraphRelationship(
                type="HAS_DOCUMENT",
                source_id=kb_node.id,
                target_id=document_node.id,
            ),
        ]
        relationships.extend(
            GraphRelationship(
                type="CONTAINS",
                source_id=document_node.id,
                target_id=self._chunk_node_id(bundle, chunk.chunk_id),
            )
            for chunk in bundle.chunks
        )
        for chunk in bundle.chunks:
            chunk_node_id = self._chunk_node_id(bundle, chunk.chunk_id)
            if chunk.parent_chunk_id:
                self._require_chunk(chunks_by_id, chunk.parent_chunk_id, "parent_chunk_id")
                relationships.append(
                    GraphRelationship(
                        type="CHILD_OF",
                        source_id=chunk_node_id,
                        target_id=self._chunk_node_id(bundle, chunk.parent_chunk_id),
                    )
                )
            if chunk.next_chunk_id:
                self._require_chunk(chunks_by_id, chunk.next_chunk_id, "next_chunk_id")
                relationships.append(
                    GraphRelationship(
                        type="NEXT",
                        source_id=chunk_node_id,
                        target_id=self._chunk_node_id(bundle, chunk.next_chunk_id),
                    )
                )

        return GraphProjection(
            nodes=(tenant_node, kb_node, document_node, *chunk_nodes),
            relationships=tuple(relationships),
        )

    def _kb_node(self, bundle: IndexingBundle) -> GraphNode:
        return GraphNode(
            id=self._kb_node_id(bundle),
            label="Kb",
            properties={
                "graph_node_id": self._kb_node_id(bundle),
                "tenant_id": bundle.tenant_id,
                "kb_id": bundle.kb_id,
                "graph_projection_strategy": self.name,
            },
        )

    def _document_node(self, bundle: IndexingBundle, operation_id: str) -> GraphNode:
        return GraphNode(
            id=self._document_node_id(bundle),
            label="Document",
            properties={
                **self._metadata_for_graph(self._shared_metadata(bundle.chunks)),
                "graph_node_id": self._document_node_id(bundle),
                "tenant_id": bundle.tenant_id,
                "kb_id": bundle.kb_id,
                "document_id": bundle.document_id,
                "operation_id": operation_id,
                "chunking_strategy": bundle.strategy,
                "graph_projection_strategy": self.name,
            },
        )

    def _chunk_node(
        self, bundle: IndexingBundle, chunk: IndexedChunk, operation_id: str
    ) -> GraphNode:
        return GraphNode(
            id=self._chunk_node_id(bundle, chunk.chunk_id),
            label="Chunk",
            properties={
                **self._metadata_for_graph(chunk.metadata),
                "graph_node_id": self._chunk_node_id(bundle, chunk.chunk_id),
                "tenant_id": bundle.tenant_id,
                "kb_id": bundle.kb_id,
                "chunk_id": chunk.chunk_id,
                "qdrant_point_id": chunk.qdrant_point_id,
                "document_id": bundle.document_id,
                "operation_id": operation_id,
                "parent_chunk_id": chunk.parent_chunk_id,
                "ordinal": chunk.metadata.get("ordinal"),
                "token_count": chunk.metadata.get("token_count"),
                "graph_projection_strategy": self.name,
            },
        )

    @staticmethod
    def _chunks_by_id(chunks: tuple[IndexedChunk, ...]) -> dict[str, IndexedChunk]:
        result = {chunk.chunk_id: chunk for chunk in chunks}
        if len(result) != len(tuple(chunks)):
            raise ValueError("bundle chunk IDs must be unique")
        return result

    @staticmethod
    def _require_chunk(
        chunks_by_id: dict[str, IndexedChunk], chunk_id: str, field_name: str
    ) -> None:
        if chunk_id not in chunks_by_id:
            raise ValueError(f"{field_name} must reference a chunk in the same bundle")

    @staticmethod
    def _shared_metadata(chunks: tuple[IndexedChunk, ...]) -> dict[str, object]:
        if not chunks:
            return {}
        first_metadata = chunks[0].metadata
        return {
            key: value
            for key, value in first_metadata.items()
            if all(chunk.metadata.get(key) == value for chunk in chunks)
        }

    @staticmethod
    def _metadata_for_graph(metadata: dict[str, object]) -> dict[str, object]:
        """Make known structured payload fields legal Neo4j properties.

        Qdrant retains the original JSON metadata.  Neo4j has no map property
        type, so provenance is represented there as stable JSON while all
        other unsupported nested fields remain fail-closed in the adapter.
        """
        properties = dict(metadata)
        provenance = properties.pop("provenance", None)
        if provenance is not None:
            try:
                properties["provenance_json"] = json.dumps(
                    provenance,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("chunk provenance must be JSON-serializable") from exc
        return properties

    @staticmethod
    def _document_node_id(bundle: IndexingBundle) -> str:
        return f"document:{bundle.tenant_id}:{bundle.kb_id}:{bundle.document_id}"

    @staticmethod
    def _tenant_node_id(bundle: IndexingBundle) -> str:
        return f"tenant:{bundle.tenant_id}"

    @staticmethod
    def _kb_node_id(bundle: IndexingBundle) -> str:
        return f"kb:{bundle.tenant_id}:{bundle.kb_id}"

    @staticmethod
    def _chunk_node_id(bundle: IndexingBundle, chunk_id: str) -> str:
        return f"chunk:{bundle.tenant_id}:{bundle.kb_id}:{bundle.document_id}:{chunk_id}"

    def _tenant_node(self, bundle: IndexingBundle) -> GraphNode:
        return GraphNode(
            id=self._tenant_node_id(bundle),
            label="Tenant",
            properties={
                "graph_node_id": self._tenant_node_id(bundle),
                "tenant_id": bundle.tenant_id,
                "graph_projection_strategy": self.name,
            },
        )
