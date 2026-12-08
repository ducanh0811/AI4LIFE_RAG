
import pytest

from packages.llm_json import JsonLLMConfig, JsonLLMResult
from packages.modules.ingestion.api.schemas import NormalizedDocumentRequest
from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.services.chunking.token_counter import RegexTokenCounter
from scripts.prepare_book import prepare_book_text, write_prepared


class Client:
    config = JsonLLMConfig("https://fixture/v1", "", "fixture", 30, 4096)
    calls = 0
    usage = None

    async def complete_json(self, *, messages, schema, validator=None):
        import json

        self.calls += 1
        data = json.loads(messages[1]["content"])
        meta = {"title": "Truyền dữ liệu", "summary": "Bus truyền dữ liệu giữa các trạm.",
                "keywords": ["bus", "dữ liệu", "trạm"]}
        if "units" in data:
            ids = [unit["unit_id"] for unit in data["units"]]
            value = {"sections": [{**meta, "start_unit": ids[0], "end_unit": ids[-1], "evidence_unit_ids": ids}]}
        else:
            value = {**meta, "evidence_unit_ids": [data["allowed_unit_ids"][0]]}
        value = schema.model_validate(value)
        if validator:
            validator(value)
        return JsonLLMResult(value, None, "fixture", 1)


async def test_standalone_preparation_exports_chunks_with_metadata_and_resumes_from_cache(tmp_path):
    client = Client()
    text = "<!-- page 1 -->\n# Bus\nBus truyền dữ liệu. Các trạm dùng chung đường truyền."
    kwargs = dict(text=text, source_uri="local://book.md", settings=Settings(_env_file=None),
                  client=client, token_counter=RegexTokenCounter(), cache_dir=tmp_path / "cache")
    first = await prepare_book_text(**kwargs)
    calls = client.calls
    second = await prepare_book_text(**kwargs)
    assert client.calls == calls
    assert first.prepared_chunks == second.prepared_chunks
    assert first.preparation["numbered_text"].startswith("[1]")
    target = tmp_path / "book.chunks.json"
    write_prepared(target, first)
    loaded = NormalizedDocumentRequest.model_validate_json(target.read_text(encoding="utf-8"))
    assert loaded.text == text
    assert loaded.prepared_chunks[0].summary
    assert len(loaded.prepared_chunks[0].keywords) == 3


def test_output_never_overwrites_the_source_markdown(tmp_path):
    from tests.ingestion.test_prepared_chunks import prepared_payload

    with pytest.raises(ValueError, match="chunks.json"):
        write_prepared(tmp_path / "book.md", NormalizedDocumentRequest.model_validate(prepared_payload()))


async def test_parallel_preparation_preserves_source_order_and_bounds_provider_requests(tmp_path):
    import asyncio
    from collections import defaultdict

    class DelayedClient(Client):
        def __init__(self):
            self.active = defaultdict(int)
            self.peak = defaultdict(int)

        async def complete_json(self, **kwargs):
            name = kwargs['schema'].__name__
            self.active[name] += 1
            self.peak[name] = max(self.peak[name], self.active[name])
            await asyncio.sleep(0.02)
            try:
                return await super().complete_json(**kwargs)
            finally:
                self.active[name] -= 1

    client = DelayedClient()
    text = '# A\nBus one.\n# B\nBus two.\n# C\nBus three.'
    result = await prepare_book_text(text=text, source_uri='local://book.md',
        settings=Settings(_env_file=None), client=client, token_counter=RegexTokenCounter(),
        cache_dir=tmp_path, concurrency=2)
    assert [chunk.text for chunk in result.prepared_chunks] == ['Bus one.', 'Bus two.', 'Bus three.']
    assert client.peak['SectionResponse'] == 2
    assert client.peak['ChunkMetadata'] == 0  # exact sections already have chunk-grounded metadata


async def test_failed_preparation_stops_queued_provider_requests(tmp_path):
    import asyncio

    class FailingClient(Client):
        started = 0

        async def complete_json(self, **kwargs):
            self.started += 1
            first = self.started == 1
            await asyncio.sleep(0.01 if first else 0.2)
            if first:
                raise ValueError('provider failed')
            return await super().complete_json(**kwargs)

    client = FailingClient()
    with pytest.raises(ValueError, match='provider failed'):
        await prepare_book_text(text='\n'.join(f'# H{i}\nSentence {i}.' for i in range(8)),
            source_uri='local://book.md', settings=Settings(_env_file=None), client=client,
            token_counter=RegexTokenCounter(), cache_dir=tmp_path, concurrency=2)
    started_at_failure = client.started
    await asyncio.sleep(0.5)
    assert client.started == started_at_failure
    assert client.started < 8
