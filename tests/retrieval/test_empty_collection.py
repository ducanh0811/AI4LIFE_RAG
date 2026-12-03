import httpx
import pytest
from qdrant_client import models

from packages.modules.retrieval.integrations.hybrid import QdrantHybridSearcher


async def test_empty_install_has_no_results_until_first_ingestion_creates_collection():
    class EmptyQdrant:
        async def collection_exists(self, *, collection_name):
            assert collection_name == "default"
            return False

        async def query_points(self, **kwargs):
            raise AssertionError("cannot query a collection which does not exist")

    # Inject the client without opening a real network connection in a unit test.
    searcher = object.__new__(QdrantHybridSearcher)
    searcher._models = models
    searcher._client = EmptyQdrant()
    assert (
        await searcher.search(
            collection="default",
            dense_vector=[1.0],
            query_text="hello",
            tenant_id="default",
            document_ids=None,
            extra_filters={"kb_id": "default"},
            top_n=50,
            mode="hybrid",
        )
        == []
    )


async def test_connection_failure_is_not_mistaken_for_an_empty_collection():
    class UnavailableQdrant:
        async def collection_exists(self, **kwargs):
            raise httpx.ConnectError("Qdrant unavailable")

    searcher = object.__new__(QdrantHybridSearcher)
    searcher._client = UnavailableQdrant()
    with pytest.raises(httpx.ConnectError):
        await searcher.search(
            collection="default",
            dense_vector=[1.0],
            query_text="hello",
            tenant_id="default",
            document_ids=None,
            extra_filters={},
            top_n=50,
            mode="hybrid",
        )
