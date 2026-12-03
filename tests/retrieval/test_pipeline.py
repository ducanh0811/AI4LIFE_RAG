from packages.modules.retrieval.integrations.hybrid import InMemoryHybridSearcher
from packages.modules.retrieval.integrations.rerank import IdentityReranker
from packages.modules.retrieval.services.pipeline import RetrievalPipeline


class Embedder:
    def embed_query(self, text):
        return [1.0, 0.0]


def pipeline():
    search = InMemoryHybridSearcher()
    for pid, kb, tenant, text in [
        ("current", "kb", "tenant", "current source"),
        ("second", "kb", "tenant", "second source"),
        ("other-kb", "other", "tenant", "other knowledge"),
        ("other-tenant", "kb", "other", "other collection"),
    ]:
        search.add(
            collection=tenant,
            point_id=pid,
            vector=[1, 0],
            payload={
                "tenant_id": tenant,
                "kb_id": kb,
                "chunk_id": pid,
                "document_id": "doc",
                "source_text": text,
                "ordinal": 0,
            },
        )
    return RetrievalPipeline(
        embedder=Embedder(),
        searcher=search,
        reranker=IdentityReranker(),
        tenant_id="tenant",
        kb_ids=["kb"],
    )


async def test_retrieval_requires_no_neo4j_or_version_reader():
    result = await pipeline().retrieve(message="question")
    assert [p.chunk_id for p in result] == ["current", "second"]
    assert result[0].text == "current source"


async def test_explicit_kb_is_a_data_filter_without_access_grants():
    result = await pipeline().retrieve(message="question", kb_ids=["other"])
    assert [p.chunk_id for p in result] == ["other-kb"]


async def test_sparse_search_does_not_call_embedding():
    class NoEmbedder:
        def embed_query(self, text):
            raise AssertionError("sparse search must not embed")

    instance = pipeline()
    instance.embedder = NoEmbedder()
    assert await instance.retrieve(message="question", mode="sparse")


async def test_reranker_receives_all_search_hits_and_top_k():
    class Reranker:
        async def rerank(self, *, query, passages, top_k):
            assert [p.chunk_id for p in passages] == ["current", "second"]
            assert top_k == 1
            return passages[:top_k]

    instance = pipeline()
    instance.reranker = Reranker()
    assert len(await instance.retrieve(message="question", top_k=1)) == 1


async def test_search_hits_are_deduplicated_before_reranking_without_a_graph_lookup():
    from packages.modules.retrieval.domain.models import ScoredChunk

    class Searcher:
        async def search(self, **kwargs):
            return [
                ScoredChunk("same", 0.5, {"source_text": "duplicate", "chunk_id": "same"}),
                ScoredChunk("same", 0.9, {"source_text": "best copy", "chunk_id": "same"}),
                ScoredChunk("other", 0.7, {"source_text": "other", "chunk_id": "other"}),
            ]

    class Reranker:
        async def rerank(self, *, query, passages, top_k):
            assert [(p.chunk_id, p.text) for p in passages] == [
                ("same", "best copy"),
                ("other", "other"),
            ]
            return passages[:top_k]

    instance = RetrievalPipeline(
        embedder=Embedder(),
        searcher=Searcher(),
        reranker=Reranker(),
        tenant_id="tenant",
        kb_ids=["kb", "kb", "other"],
        reorder=False,
    )
    result = await instance.retrieve(message="question", top_k=2)
    assert [p.chunk_id for p in result] == ["same", "other"]
