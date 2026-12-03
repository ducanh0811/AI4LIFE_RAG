import httpx

from packages.modules.ingestion.integrations.embedding import EmbeddingService
from packages.modules.retrieval.integrations.embedder import ProviderEmbedder
from packages.modules.retrieval.integrations.rerank import HttpReranker
from packages.modules.retrieval.public import RetrievedPassage


def test_embedding_adapters_send_provider_key():
    def handler(request):
        assert request.headers["authorization"] == "Bearer embedding-secret"
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        service = EmbeddingService(
            url="http://provider/embed", model="m", api_key="embedding-secret", client=client
        )
        assert service.get_embeddings(["text"]) == [[0.1, 0.2]]
    provider = ProviderEmbedder(
        url="http://provider/embed",
        model="m",
        api_key="embedding-secret",
        transport=httpx.MockTransport(handler),
    )
    try:
        assert provider.embed_query("text") == [0.1, 0.2]
    finally:
        provider.close()


async def test_rerank_sends_provider_key_and_preserves_ranking():
    def handler(request):
        assert request.headers["authorization"] == "Bearer rerank-secret"
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.9}]})

    reranker = HttpReranker(
        url="http://provider/rerank",
        model="m",
        api_key="rerank-secret",
        transport=httpx.MockTransport(handler),
    )
    passage = RetrievedPassage(
        chunk_id="c", doc_id="d", kb_id="kb", text="text", score=0.1, heading_path=[]
    )
    result = await reranker.rerank(query="q", passages=[passage], top_k=1)
    assert result[0].score == 0.9
