import pytest


class Graph:
    async def next_chunks(self, *, chunk_id, operation_id, limit):
        return ["b", "c"][:limit]


class Chunks:
    async def by_ids(self, chunk_ids):
        return {
            "a": {"chunk_id": "a", "ingestion_job_id": "job", "source_text": "seed"},
            "b": {"chunk_id": "b", "ingestion_job_id": "job", "source_text": "next"},
            "c": {"chunk_id": "c", "ingestion_job_id": "other", "source_text": "private"},
        }


async def test_expansion_is_bounded_and_excludes_other_jobs():
    from packages.modules.retrieval.services.expansion import ContextExpansion

    service = ContextExpansion(graph=Graph(), chunks=Chunks())
    result = await service.expand(chunk_id="a", limit=1)
    assert result["seed"]["source_text"] == "seed"
    assert [item["chunk_id"] for item in result["neighbors"]] == ["b"]
    with pytest.raises(RuntimeError, match="NEXT"):
        await service.expand(chunk_id="a", limit=2)
    with pytest.raises(ValueError):
        await service.expand(chunk_id="a", limit=11)


async def test_expansion_rejects_replacement_during_read(tmp_path):
    from packages.modules.ingestion.integrations.artifacts import IngestionArtifacts
    from packages.modules.retrieval.services.expansion import ContextExpansion

    store = IngestionArtifacts(tmp_path)
    store.complete("job", {})

    class ReplacingGraph(Graph):
        async def next_chunks(self, **kwargs):
            store.complete("replacement", {})
            return ["b"]

    with pytest.raises(RuntimeError, match="changed"):
        await ContextExpansion(graph=ReplacingGraph(), chunks=Chunks(), artifacts=store).expand(
            chunk_id="a"
        )
