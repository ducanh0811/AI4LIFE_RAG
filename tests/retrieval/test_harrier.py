import json

import httpx
import pytest

from packages.modules.ingestion.integrations.embedding import EmbeddingService
from packages.modules.retrieval.integrations.embedder import ProviderEmbedder

MODEL = "microsoft/harrier-oss-v1-0.6b"


def test_harrier_adds_retrieval_instruction_to_queries_only():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"data": [{"embedding": [0.1] * 1024}]})

    provider = ProviderEmbedder(
        url="http://embed", model=MODEL, transport=httpx.MockTransport(handler)
    )
    try:
        assert len(provider.embed_query("question")) == 1024
        assert bodies[-1]["input"] == [
            "Instruct: Given a web search query, retrieve relevant "
            "passages that answer the query\nQuery: question"
        ]
        provider.embed_texts(["document"])
        assert bodies[-1]["input"] == ["document"]
    finally:
        provider.close()


def test_harrier_ingestion_keeps_documents_unprefixed_and_rejects_wrong_dimensions():
    def handler(request):
        assert json.loads(request.content)["input"] == ["document"]
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        service = EmbeddingService(url="http://embed", model=MODEL, client=client)
        with pytest.raises(ValueError, match="1024"):
            service.get_embeddings(["document"])


def test_harrier_query_rejects_wrong_dimensions():
    provider = ProviderEmbedder(
        url="http://embed",
        model=MODEL,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"data": [{"embedding": [0.1]}]})
        ),
    )
    try:
        with pytest.raises(RuntimeError, match="1024"):
            provider.embed_query("question")
    finally:
        provider.close()
