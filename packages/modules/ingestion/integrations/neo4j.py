"""Neo4j Bolt adapter for idempotently persisting a graph projection."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from neo4j import GraphDatabase

from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.domain.indexing import GraphNode, GraphProjection, GraphRelationship

_NODE_LABELS = {"Tenant", "Kb", "Document", "Chunk"}
_RELATIONSHIP_TYPES = {"HAS_KB", "HAS_DOCUMENT", "CONTAINS", "CHILD_OF", "NEXT"}

_CONSTRAINTS = (
    "CREATE CONSTRAINT tenant_graph_node_id IF NOT EXISTS "
    "FOR (node:Tenant) REQUIRE node.graph_node_id IS UNIQUE",
    "CREATE CONSTRAINT kb_graph_node_id IF NOT EXISTS "
    "FOR (node:Kb) REQUIRE node.graph_node_id IS UNIQUE",
    "CREATE CONSTRAINT document_graph_node_id IF NOT EXISTS "
    "FOR (node:Document) REQUIRE node.graph_node_id IS UNIQUE",
    "CREATE CONSTRAINT chunk_graph_node_id IF NOT EXISTS "
    "FOR (node:Chunk) REQUIRE node.graph_node_id IS UNIQUE",
)

_NODE_QUERIES = {
    "Tenant": (
        "UNWIND $nodes AS row MERGE (node:Tenant {graph_node_id: row.id}) "
        "SET node += row.properties"
    ),
    "Kb": (
        "UNWIND $nodes AS row MERGE (node:Kb {graph_node_id: row.id}) SET node += row.properties"
    ),
    "Document": (
        "UNWIND $nodes AS row "
        "MERGE (node:Document {graph_node_id: row.id}) "
        "SET node += row.properties"
    ),
    "Chunk": (
        "UNWIND $nodes AS row MERGE (node:Chunk {graph_node_id: row.id}) SET node += row.properties"
    ),
}

_RELATIONSHIP_QUERIES = {
    "HAS_KB": (
        "UNWIND $relationships AS row "
        "MATCH (source:Tenant {graph_node_id: row.source_id}) "
        "MATCH (target:Kb {graph_node_id: row.target_id}) "
        "MERGE (source)-[relationship:HAS_KB]->(target) SET relationship += row.properties"
    ),
    "HAS_DOCUMENT": (
        "UNWIND $relationships AS row "
        "MATCH (source:Kb {graph_node_id: row.source_id}) "
        "MATCH (target:Document {graph_node_id: row.target_id}) "
        "MERGE (source)-[relationship:HAS_DOCUMENT]->(target) SET relationship += row.properties"
    ),
    "CONTAINS": (
        "UNWIND $relationships AS row "
        "MATCH (source:Document {graph_node_id: row.source_id}) "
        "MATCH (target:Chunk {graph_node_id: row.target_id}) "
        "MERGE (source)-[relationship:CONTAINS]->(target) SET relationship += row.properties"
    ),
    "CHILD_OF": (
        "UNWIND $relationships AS row "
        "MATCH (source:Chunk {graph_node_id: row.source_id}) "
        "MATCH (target:Chunk {graph_node_id: row.target_id}) "
        "MERGE (source)-[relationship:CHILD_OF]->(target) SET relationship += row.properties"
    ),
    "NEXT": (
        "UNWIND $relationships AS row "
        "MATCH (source:Chunk {graph_node_id: row.source_id}) "
        "MATCH (target:Chunk {graph_node_id: row.target_id}) "
        "MERGE (source)-[relationship:NEXT]->(target) SET relationship += row.properties"
    ),
}

_CLEAR_INDEXING_GRAPH = (
    "MATCH (node) WHERE node:Tenant OR node:Kb OR node:Document OR node:Chunk DETACH DELETE node"
)


class Neo4jGraphAdapter:
    """Persist graph projections through a reusable, thread-safe Bolt driver."""

    def __init__(self, *, driver: Any, database: str = "neo4j") -> None:
        self._driver = driver
        self._database = database

    @classmethod
    def from_settings(cls, settings: Settings) -> Neo4jGraphAdapter:
        if not settings.neo4j_user or not settings.neo4j_password:
            raise ValueError("NEO4J_USER and NEO4J_PASSWORD must both be configured")
        return cls(
            driver=GraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_user, settings.neo4j_password),
            ),
            database=settings.neo4j_database,
        )

    def verify_connection(self) -> None:
        """Verify Bolt authentication and execute a minimal read query."""
        self._driver.verify_connectivity()
        with self._driver.session(database=self._database) as session:
            result = session.run("RETURN 1 AS connected")
            record = result.single()
            if record is None or record["connected"] != 1:
                raise RuntimeError("Neo4j connection probe returned an unexpected result")

    def ensure_constraints(self) -> None:
        """Create graph identity constraints once, using Neo4j's idempotent DDL."""
        with self._driver.session(database=self._database) as session:
            for statement in _CONSTRAINTS:
                session.run(statement).consume()

    def clear_indexing_graph(self) -> None:
        """Delete only Kb/Document/Chunk nodes and their relationships from this database."""
        with self._driver.session(database=self._database) as session:
            session.execute_write(self._clear_indexing_graph_transaction)

    def upsert(self, projection: GraphProjection) -> None:
        """MERGE every node and directed edge in one retryable write transaction."""
        self._validate_projection(projection)
        self.ensure_constraints()
        nodes_by_label = self._nodes_by_label(projection.nodes)
        relationships_by_type = self._relationships_by_type(projection.relationships)
        with self._driver.session(database=self._database) as session:
            session.execute_write(self._upsert_transaction, nodes_by_label, relationships_by_type)

    def delete_knowledge_base(self, *, tenant_id: str, kb_id: str) -> dict[str, int]:
        """Delete an entire KB subgraph (Documents/Chunks + the Kb).

        Returns the number of documents and chunks removed.
        """
        with self._driver.session(database=self._database) as session:
            return session.execute_write(self._delete_knowledge_base_transaction, tenant_id, kb_id)

    def delete_document(
        self,
        *,
        tenant_id: str,
        kb_id: str,
        document_id: str,
        operation_id: str | None = None,
    ) -> None:
        """Delete document nodes/chunks, optionally restricted to one ingestion job."""
        with self._driver.session(database=self._database) as session:
            session.execute_write(
                self._delete_document_transaction,
                tenant_id,
                kb_id,
                document_id,
                operation_id,
            )

    @staticmethod
    def _delete_document_transaction(
        transaction: Any,
        tenant_id: str,
        kb_id: str,
        document_id: str,
        operation_id: str | None = None,
    ) -> None:
        transaction.run(
            """
            MATCH (node {tenant_id: $tenant_id, kb_id: $kb_id, document_id: $document_id})
            WHERE (node:Document OR node:Chunk)
              AND ($operation_id IS NULL OR node.operation_id = $operation_id)
            DETACH DELETE node
            """,
            tenant_id=tenant_id,
            kb_id=kb_id,
            document_id=document_id,
            operation_id=operation_id,
        ).consume()

    def close(self) -> None:
        self._driver.close()

    @staticmethod
    def _clear_indexing_graph_transaction(transaction: Any) -> None:
        transaction.run(_CLEAR_INDEXING_GRAPH).consume()

    @staticmethod
    def _upsert_transaction(
        transaction: Any,
        nodes_by_label: dict[str, list[dict[str, object]]],
        relationships_by_type: dict[str, list[dict[str, object]]],
    ) -> None:
        # Replacement and insertion share a transaction, so obsolete chunks and
        # topology cannot survive a successful document write.
        for document in nodes_by_label.get("Document", []):
            properties = document["properties"]
            Neo4jGraphAdapter._delete_document_transaction(
                transaction,
                properties["tenant_id"],
                properties["kb_id"],
                properties["document_id"],
                None,
            )
        for label, nodes in nodes_by_label.items():
            transaction.run(_NODE_QUERIES[label], nodes=nodes).consume()
        for relationship_type, relationships in relationships_by_type.items():
            transaction.run(
                _RELATIONSHIP_QUERIES[relationship_type], relationships=relationships
            ).consume()

    @staticmethod
    def _delete_knowledge_base_transaction(
        transaction: Any,
        tenant_id: str,
        kb_id: str,
    ) -> dict[str, int]:
        result = transaction.run(
            """
            OPTIONAL MATCH (kb:Kb {graph_node_id: $kb_node_id})
            OPTIONAL MATCH (kb)-[:HAS_DOCUMENT]->(d:Document)
            OPTIONAL MATCH (d)-[:CONTAINS]->(c:Chunk)
            WITH kb,
                 collect(DISTINCT d) AS docs,
                 collect(DISTINCT c) AS chunks
            WITH kb, docs, chunks,
                 size(docs) AS doc_count, size(chunks) AS chunk_count
            FOREACH (x IN chunks | DETACH DELETE x)
            FOREACH (x IN docs | DETACH DELETE x)
            FOREACH (x IN CASE WHEN kb IS NULL THEN [] ELSE [kb] END | DETACH DELETE x)
            RETURN doc_count AS documents, chunk_count AS chunks
            """,
            kb_node_id=f"kb:{tenant_id}:{kb_id}",
        )
        record = result.single()
        if record is None:
            return {"documents": 0, "chunks": 0}
        return {
            "documents": int(record["documents"] or 0),
            "chunks": int(record["chunks"] or 0),
        }

    @staticmethod
    def _validate_projection(projection: GraphProjection) -> None:
        node_ids = {node.id for node in projection.nodes}
        if len(node_ids) != len(projection.nodes):
            raise ValueError("graph node IDs must be unique")
        for node in projection.nodes:
            if node.label not in _NODE_LABELS:
                raise ValueError(f"unsupported Neo4j node label: {node.label}")
        for relationship in projection.relationships:
            if relationship.type not in _RELATIONSHIP_TYPES:
                raise ValueError(f"unsupported Neo4j relationship type: {relationship.type}")
            if relationship.source_id not in node_ids or relationship.target_id not in node_ids:
                raise ValueError("graph relationship endpoints must exist in the projection")

    @classmethod
    def _nodes_by_label(cls, nodes: Iterable[GraphNode]) -> dict[str, list[dict[str, object]]]:
        result: dict[str, list[dict[str, object]]] = defaultdict(list)
        for node in nodes:
            result[node.label].append(
                {"id": node.id, "properties": cls._properties_for_neo4j(node.properties)}
            )
        return dict(result)

    @staticmethod
    def _relationships_by_type(
        relationships: Iterable[GraphRelationship],
    ) -> dict[str, list[dict[str, object]]]:
        result: dict[str, list[dict[str, object]]] = defaultdict(list)
        for relationship in relationships:
            result[relationship.type].append(
                {
                    "source_id": relationship.source_id,
                    "target_id": relationship.target_id,
                    "properties": Neo4jGraphAdapter._properties_for_neo4j(relationship.properties),
                }
            )
        return dict(result)

    @staticmethod
    def _properties_for_neo4j(properties: dict[str, object]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in properties.items():
            if value is None:
                continue
            if isinstance(value, tuple):
                value = list(value)
            if isinstance(value, (str, int, float, bool)):
                result[key] = value
            elif isinstance(value, list) and all(
                isinstance(item, (str, int, float, bool)) for item in value
            ):
                result[key] = value
            else:
                raise ValueError(f"Neo4j property '{key}' must be a scalar or list of scalars")
        return result
