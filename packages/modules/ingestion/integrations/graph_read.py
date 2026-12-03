"""Async Neo4j reader for the document subgraph inspection endpoint.

Separate from the write adapter (``Neo4jGraphAdapter``, sync, used by the Celery
worker). The API reads the projected topology for one document so the
frontend can visualize the real graph (document + chunks + CONTAINS/NEXT/CHILD_OF).
"""

from __future__ import annotations

from typing import Any

from packages.modules.ingestion.core.config import Settings

_SUBGRAPH_CYPHER = """
MATCH (d:Document {tenant_id:$tenant_id, kb_id:$kb_id,
                   document_id:$document_id})
OPTIONAL MATCH (d)-[:CONTAINS]->(ch:Chunk)
WITH d, collect(DISTINCT ch) AS chunks
OPTIONAL MATCH (a:Chunk)-[r:NEXT|CHILD_OF]->(b:Chunk)
WHERE a IN chunks AND b IN chunks
RETURN
  {labels: labels(d), properties: properties(d)} AS document,
  [c IN chunks | {labels: labels(c), properties: properties(c)}] AS chunks,
  [rel IN collect(DISTINCT r) WHERE rel IS NOT NULL |
     {type: type(rel), source: startNode(rel).chunk_id, target: endNode(rel).chunk_id,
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
        tenant_id: str,
        kb_id: str,
        document_id: str,
    ) -> dict | None:
        async with self._driver.session(database=self._database) as session:
            result = await session.run(
                _SUBGRAPH_CYPHER,
                tenant_id=tenant_id,
                kb_id=kb_id,
                document_id=document_id,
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

    async def close(self) -> None:
        await self._driver.close()
