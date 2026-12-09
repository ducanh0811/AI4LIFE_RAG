import json

import httpx
import pytest

from packages.embedding_contract import (
    HARRIER_QUERY_PREFIX,
    is_harrier_06b,
    is_harrier_model,
    query_input,
    validate_dimensions,
)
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


@pytest.mark.parametrize(
    "alias",
    [
        "microsoft/harrier-oss-v1-0.6b",
        "Microsoft/Harrier-OSS-v1-0.6B",
        "/models/harrier-0.6b",
        "/models/harrier-oss-v1-0.6b/",
        r"D:\models\harrier-0.6b",
        "harrier-oss-v1-0.6b:fp16",
        "harrier-06b",
    ],
)
def test_harrier_local_paths_and_aliases_keep_prefix_and_dimension_check(alias):
    assert is_harrier_model(alias) is True
    assert is_harrier_06b(alias) is True
    prefixed = query_input(alias, "Profibus là gì?")
    assert prefixed == HARRIER_QUERY_PREFIX + "Profibus là gì?"
    # Idempotent: calling twice does not double-prefix.
    assert query_input(alias, prefixed) == prefixed
    with pytest.raises(ValueError, match="1024"):
        validate_dimensions(alias, [[0.1] * 768])


def test_harrier_non_06b_gets_prefix_without_1024_dim_restriction():
    for alias in ("/models/harrier", "microsoft/harrier-oss-v1-27b"):
        assert is_harrier_model(alias) is True
        assert is_harrier_06b(alias) is False
        assert query_input(alias, "question") == HARRIER_QUERY_PREFIX + "question"
        validate_dimensions(alias, [[0.1] * 2048])


@pytest.mark.parametrize("other", ["BAAI/bge-m3", "text-embedding-3-small", "charrier-embed", ""])
def test_non_harrier_models_are_not_prefixed_or_constrained(other):
    assert is_harrier_model(other) is False
    assert is_harrier_06b(other) is False
    assert query_input(other, "question") == "question"
    validate_dimensions(other, [[0.1] * 384])
