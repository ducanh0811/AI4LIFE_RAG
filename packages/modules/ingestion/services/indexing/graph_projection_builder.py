"""Project an indexing bundle into a Neo4j-ready topology without a DB client."""

from __future__ import annotations

from packages.modules.ingestion.domain.indexing import (
    GraphNode,
    GraphProjection,
    GraphRelationship,
    IndexedChunk,
    IndexingBundle,
)


class GraphProjectionBuilder:
    """Create the current document and chunk graph contracts."""

    name = "neo4j-graph-projection-v1"

    def build(self, bundle: IndexingBundle, *, operation_id: str) -> GraphProjection:
        chunks_by_id = self._chunks_by_id(bundle.chunks)
        document_node = self._document_node(bundle, operation_id)
        chunk_nodes = tuple(
            self._chunk_node(bundle, chunk, operation_id) for chunk in bundle.chunks
        )

        relationships: list[GraphRelationship] = []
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
            nodes=(document_node, *chunk_nodes),
            relationships=tuple(relationships),
        )

    def _document_node(self, bundle: IndexingBundle, operation_id: str) -> GraphNode:
        return GraphNode(
            id=self._document_node_id(bundle),
            label="Document",
            properties={
                **self._source_metadata(self._shared_metadata(bundle.chunks)),
                "graph_node_id": self._document_node_id(bundle),
                "operation_id": operation_id,
            },
        )

    def _chunk_node(
        self, bundle: IndexingBundle, chunk: IndexedChunk, operation_id: str
    ) -> GraphNode:
        return GraphNode(
            id=self._chunk_node_id(bundle, chunk.chunk_id),
            label="Chunk",
            properties={
                **self._source_metadata(chunk.metadata),
                "graph_node_id": self._chunk_node_id(bundle, chunk.chunk_id),
                "chunk_id": chunk.chunk_id,
                "qdrant_point_id": chunk.qdrant_point_id,
                "operation_id": operation_id,
                "parent_chunk_id": chunk.parent_chunk_id,
                "ordinal": chunk.metadata.get("ordinal"),
                "token_count": chunk.metadata.get("token_count"),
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
    def _source_metadata(metadata: dict[str, object]) -> dict[str, object]:
        return {
            key: metadata[key]
            for key in ("source_uri", "ingestion_job_id")
            if key in metadata
        }

    @staticmethod
    def _document_node_id(bundle: IndexingBundle) -> str:
        return "document"

    @staticmethod
    def _chunk_node_id(bundle: IndexingBundle, chunk_id: str) -> str:
        return f"chunk:{chunk_id}"
