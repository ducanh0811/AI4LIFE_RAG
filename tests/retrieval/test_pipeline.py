from packages.modules.retrieval.integrations.hybrid import InMemoryHybridSearcher
from packages.modules.retrieval.services.pipeline import RetrievalPipeline


class Embedder:
    def embed_query(self, text):
        return [1.0, 0.0]


def pipeline():
    search = InMemoryHybridSearcher()
    for pid, collection, text in [
        ("current", "document_chunks", "current source"),
        ("second", "document_chunks", "second source"),
        ("other", "other_collection", "other collection"),
    ]:
        search.add(
            collection=collection,
            point_id=pid,
            vector=[1, 0],
            payload={
                "chunk_id": pid,
                "source_text": text,
                "ordinal": 0,
            },
        )
    return RetrievalPipeline(
        embedder=Embedder(),
        searcher=search,
        collection_name="document_chunks",
    )


async def test_retrieval_requires_no_neo4j_or_version_reader():
    result = await pipeline().retrieve(message="question")
    assert [p.chunk_id for p in result] == ["current", "second"]
    assert result[0].text == "current source"


async def test_retrieval_searches_only_the_configured_collection():
    instance = pipeline()
    instance.collection_name = "other_collection"
    result = await instance.retrieve(message="question")
    assert [p.chunk_id for p in result] == ["other"]


async def test_sparse_search_does_not_call_embedding():
    class NoEmbedder:
        def embed_query(self, text):
            raise AssertionError("sparse search must not embed")

    instance = pipeline()
    instance.embedder = NoEmbedder()
    assert await instance.retrieve(message="question", mode="sparse")


async def test_search_order_is_trimmed_to_top_k_without_a_reranker():
    instance = pipeline()
    result = await instance.retrieve(message="question", top_k=1)
    assert [p.chunk_id for p in result] == ["current"]
    assert result[0].score_provenance["final_method"] == "hybrid"


async def test_search_hits_with_repeated_ids_keep_search_order():
    from packages.modules.retrieval.domain.models import ScoredChunk

    class Searcher:
        async def search(self, **kwargs):
            return [
                ScoredChunk("same", 0.5, {"source_text": "duplicate", "chunk_id": "same"}),
                ScoredChunk("same", 0.9, {"source_text": "best copy", "chunk_id": "same"}),
                ScoredChunk("other", 0.7, {"source_text": "other", "chunk_id": "other"}),
            ]

    instance = RetrievalPipeline(
        embedder=Embedder(),
        searcher=Searcher(),
        collection_name="document_chunks",
    )
    result = await instance.retrieve(message="question", top_k=3)
    assert [p.chunk_id for p in result] == ["same", "other", "same"]
    assert [p.score for p in result] == [0.9, 0.7, 0.5]


async def test_top_k_preserves_search_relevance_order_in_context():
    from packages.modules.retrieval.domain.models import ScoredChunk
    from packages.observability import TelemetryStore

    class Searcher:
        async def search(self, **kwargs):
            return [
                ScoredChunk("d", 0.6, {"source_text": "fourth"}),
                ScoredChunk("b", 0.8, {"source_text": "second"}),
                ScoredChunk("a", 0.9, {"source_text": "first"}),
                ScoredChunk("c", 0.7, {"source_text": "third"}),
            ]

    instance = RetrievalPipeline(
        embedder=Embedder(), searcher=Searcher(), collection_name="document_chunks"
    )
    store = TelemetryStore()
    with store.trace("retrieval") as trace:
        result = await instance.retrieve(message="question", top_k=3)
    assert [p.chunk_id for p in result] == ["a", "b", "c"]
    assert [p.text for p in result] == ["first", "second", "third"]
    assert [step["name"] for step in trace.export()["steps"]] == ["query_embedding", "search"]
