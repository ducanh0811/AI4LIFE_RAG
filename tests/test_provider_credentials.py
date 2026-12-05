import httpx

from packages.modules.ingestion.integrations.embedding import EmbeddingService
from packages.modules.retrieval.integrations.embedder import ProviderEmbedder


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
