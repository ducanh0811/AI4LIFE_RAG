"""Async Neo4j reader for the document subgraph inspection endpoint.

Separate from the write adapter (``Neo4jGraphAdapter``, sync, used by the Celery
worker). The API reads the projected topology for one document so the
frontend can visualize the real graph (document + chunks + CONTAINS/NEXT).
"""

from __future__ import annotations

from typing import Any

from packages.modules.ingestion.core.config import Settings

_SUBGRAPH_CYPHER = """
MATCH (d:Document {graph_node_id: "document", operation_id:$operation_id})
OPTIONAL MATCH (d)-[ownership:CONTAINS]->(ch:Chunk)
WITH d, collect(DISTINCT ch) AS chunks, collect(DISTINCT ownership) AS ownerships
OPTIONAL MATCH (a:Chunk)-[r:NEXT]->(b:Chunk)
WHERE a IN chunks AND b IN chunks
WITH d, chunks, ownerships, collect(DISTINCT r) AS links
RETURN
  {labels: labels(d), properties: properties(d)} AS document,
  [c IN chunks | {labels: labels(c), properties: properties(c)}] AS chunks,
  [rel IN ownerships + links WHERE rel IS NOT NULL |
     {type: type(rel), source: coalesce(startNode(rel).chunk_id, startNode(rel).graph_node_id),
      target: coalesce(endNode(rel).chunk_id, endNode(rel).graph_node_id),
      properties: properties(rel)}]
     AS relationships
"""


class Neo4jSubgraphReader:
    def __init__(self, *, uri: str, user: str, password: str, database: str = "neo4j") -> None:
        from neo4j import AsyncGraphDatabase

        self._driver: Any = AsyncGraphDatabase.driver(uri, auth=(user, password))
        self._database = database

    @classmethod
    def from_settings(cls, settings: Settings) -> Neo4jSubgraphReader:
        return cls(
            uri=settings.neo4j_uri,
            user=settings.neo4j_user or "neo4j",
            password=settings.neo4j_password or "",
            database=settings.neo4j_database,
        )

    async def read_document_subgraph(
        self,
        *,
        operation_id: str,
    ) -> dict | None:
        async with self._driver.session(database=self._database) as session:
            result = await session.run(
                _SUBGRAPH_CYPHER,
                operation_id=operation_id,
            )
            record = await result.single()
        if record is None or record["document"] is None:
            return None
        return {
            "document": dict(record["document"]),
            "chunks": [dict(chunk) for chunk in record["chunks"]],
            "relationships": [dict(rel) for rel in record["relationships"]],
        }

    async def ping(self) -> None:
        """Probe graph connectivity independently of retrieval."""
        async with self._driver.session(database=self._database) as session:
            result = await session.run("RETURN 1 AS connected")
            record = await result.single()
            if record is None or record["connected"] != 1:
                raise RuntimeError("Neo4j connection probe returned an unexpected result")

    async def next_chunks(self, *, chunk_id: str, operation_id: str, limit: int):
        query = """MATCH (seed:Chunk {chunk_id:$chunk_id, operation_id:$operation_id})
        MATCH p=(seed)-[:NEXT*1..10]->(n:Chunk)
        WHERE length(p) <= $limit AND all(c IN nodes(p) WHERE c.operation_id=$operation_id)
        RETURN n.chunk_id AS chunk_id, length(p) AS distance
        ORDER BY distance LIMIT $limit"""
        async with self._driver.session(database=self._database) as session:
            result = await session.run(
                query, chunk_id=chunk_id, operation_id=operation_id, limit=limit
            )
            return [record["chunk_id"] async for record in result]

    async def close(self) -> None:
        await self._driver.close()
