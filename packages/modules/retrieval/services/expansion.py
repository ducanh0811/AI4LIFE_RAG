"""Bounded forward NEXT traversal with document ownership checks."""

from packages.modules.ingestion.core.errors import NotFoundError


class ContextExpansion:
    def __init__(self, *, graph, chunks, artifacts=None):
        self.graph, self.chunks, self.artifacts = graph, chunks, artifacts

    async def expand(self, *, chunk_id: str, limit: int = 1):
        if not 1 <= limit <= 10:
            raise ValueError("limit must be between 1 and 10")
        generation = self.artifacts.require_ready() if self.artifacts else None
        seed = (await self.chunks.by_ids([chunk_id])).get(chunk_id)
        if not seed or not seed.get("ingestion_job_id"):
            raise NotFoundError("Chunk not found")
        owner = seed["ingestion_job_id"]
        if generation is not None and owner != generation:
            raise RuntimeError("Document index changed during expansion")
        ids = await self.graph.next_chunks(chunk_id=chunk_id, operation_id=owner, limit=limit)
        payloads = await self.chunks.by_ids(ids)
        seen, neighbors = {chunk_id}, []
        for identity in ids[:limit]:
            item = payloads.get(identity)
            if identity in seen or not item or item.get("ingestion_job_id") != owner:
                raise RuntimeError(
                    "NEXT relationship is stale, cyclic or missing its indexed chunk"
                )
            seen.add(identity)
            neighbors.append(item)
        if self.artifacts:
            self.artifacts.require_ready(expected_job=generation)
        return {"seed": seed, "neighbors": neighbors}
