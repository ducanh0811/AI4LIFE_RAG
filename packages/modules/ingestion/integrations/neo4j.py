"""Neo4j Bolt adapter for idempotently persisting a graph projection."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from neo4j import GraphDatabase

from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.domain.indexing import GraphNode, GraphProjection, GraphRelationship

_NODE_LABELS = {"Document", "Chunk"}
_RELATIONSHIP_TYPES = {"CONTAINS", "CHILD_OF", "NEXT"}

_CONSTRAINTS = (
    "CREATE CONSTRAINT document_graph_node_id IF NOT EXISTS "
    "FOR (node:Document) REQUIRE node.graph_node_id IS UNIQUE",
    "CREATE CONSTRAINT chunk_graph_node_id IF NOT EXISTS "
    "FOR (node:Chunk) REQUIRE node.graph_node_id IS UNIQUE",
)

_NODE_QUERIES = {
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
    "MATCH (node) WHERE node:Document OR node:Chunk DETACH DELETE node"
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

    def upsert(self, projection: GraphProjection) -> None:
        """MERGE every node and directed edge in one retryable write transaction."""
        self._validate_projection(projection)
        self.ensure_constraints()
        nodes_by_label = self._nodes_by_label(projection.nodes)
        relationships_by_type = self._relationships_by_type(projection.relationships)
        with self._driver.session(database=self._database) as session:
            session.execute_write(self._upsert_transaction, nodes_by_label, relationships_by_type)

    def delete_document(self, *, operation_id: str | None = None) -> None:
        """Delete the current graph, optionally only when owned by this job."""
        with self._driver.session(database=self._database) as session:
            session.execute_write(self._delete_document_transaction, operation_id)

    @staticmethod
    def _delete_document_transaction(
        transaction: Any, operation_id: str | None = None
    ) -> None:
        transaction.run(
            "MATCH (node) WHERE (node:Document OR node:Chunk) "
            "AND ($operation_id IS NULL OR node.operation_id = $operation_id) "
            "DETACH DELETE node",
            operation_id=operation_id,
        ).consume()

    def close(self) -> None:
        self._driver.close()

    @staticmethod
    def _upsert_transaction(
        transaction: Any,
        nodes_by_label: dict[str, list[dict[str, object]]],
        relationships_by_type: dict[str, list[dict[str, object]]],
    ) -> None:
        # Replacement and insertion share a transaction, so obsolete chunks and
        # topology cannot survive a successful document write.
        transaction.run(_CLEAR_INDEXING_GRAPH).consume()
        for label, nodes in nodes_by_label.items():
            transaction.run(_NODE_QUERIES[label], nodes=nodes).consume()
        for relationship_type, relationships in relationships_by_type.items():
            transaction.run(
                _RELATIONSHIP_QUERIES[relationship_type], relationships=relationships
            ).consume()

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
