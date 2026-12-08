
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
