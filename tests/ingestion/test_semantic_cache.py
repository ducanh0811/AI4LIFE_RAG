
import httpx
import pytest
from pydantic import BaseModel

from packages.llm_json import JsonLLMClient, JsonLLMConfig
from packages.modules.ingestion.integrations.semantic_cache import (
    CachedJsonLLMClient,
    SemanticCache,
)


class Output(BaseModel):
    value: int


async def test_validated_cache_reuses_only_same_source_model_prompt_and_schema(tmp_path):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"value":7}'}}]})

    inner = JsonLLMClient(JsonLLMConfig("https://model.test/v1", "", "model-1"),
                          transport=httpx.MockTransport(handle), retry_delay=0)
    cache = SemanticCache(tmp_path)
    client = CachedJsonLLMClient(inner, cache=cache, source_hash="source-1", profile="book")
    try:
        messages = [{"role": "user", "content": "prompt-1"}]
        first = await client.complete_json(messages=messages, schema=Output)
        second = await client.complete_json(messages=messages, schema=Output)
        assert first.value == second.value
        assert second.cached is True and second.attempts == 0
        assert len(calls) == 1
        await client.complete_json(messages=[{"role": "user", "content": "prompt-2"}], schema=Output)
        other = CachedJsonLLMClient(inner, cache=cache, source_hash="source-2", profile="book")
        await other.complete_json(messages=messages, schema=Output)
        inner.config = JsonLLMConfig("https://model.test/v1", "", "model-2")
        await client.complete_json(messages=messages, schema=Output)
        assert len(calls) == 4
    finally:
        await client.close()


def test_partial_corrupt_or_path_escaping_cache_is_not_used(tmp_path):
    cache = SemanticCache(tmp_path)
    key = "a" * 64
    cache.put(key, {"value": 7})
    assert cache.get(key) == {"value": 7}
    path = tmp_path / (key + ".json")
    path.write_text('{"complete": false, "result": {"value": 8}}', encoding="utf-8")
    assert cache.get(key) is None
    path.write_text('{"result":', encoding="utf-8")
    assert cache.get(key) is None
    with pytest.raises(ValueError, match="cache key"):
        cache.get("../escape")
    assert not list(tmp_path.glob("*.tmp"))


async def test_invalid_domain_output_is_never_cached(tmp_path):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"value":1}'}}]})

    client = CachedJsonLLMClient(
        JsonLLMClient(JsonLLMConfig("https://model.test/v1", "", "model"),
                      transport=httpx.MockTransport(handle), retry_delay=0),
        cache=SemanticCache(tmp_path), source_hash="hash", profile="book",
    )
    try:
        def reject(output):
            raise ValueError("wrong source range")

        with pytest.raises(ValueError):
            await client.complete_json(messages=[], schema=Output, validator=reject)
        assert len(calls) == 2
        assert not list(tmp_path.glob("*.json"))
    finally:
        await client.close()
