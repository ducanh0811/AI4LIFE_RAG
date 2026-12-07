import json
from types import SimpleNamespace

import httpx
import pytest

from packages.llm_json import JsonLLMClient, JsonLLMConfig
from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.domain.chunking import NormalizedText
from packages.modules.ingestion.integrations.artifacts import IngestionArtifacts
from packages.modules.ingestion.services.semantic_preparation import BookPreparation


def test_ingestion_llm_settings_inherit_and_override_shared_provider():
    shared = SimpleNamespace(llm_base_url="https://shared.test/v1", llm_model="shared-model",
                             llm_api_key="shared-key", llm_timeout_seconds=90, llm_max_tokens=4096)
    base = Settings(_env_file=None)
    config = base.json_llm_config(shared)
    assert config.model == "shared-model" and config.api_key == "shared-key"
    override = Settings(_env_file=None, ingestion_llm_model="ingestion-model")
    assert override.json_llm_config(shared).model == "ingestion-model"
    assert base.book_enrichment_enabled is True


async def test_preparation_cache_survives_new_instance_and_source_snapshot_is_preserved(tmp_path):
    calls = []

    def handle(request):
        body = json.loads(request.content)
        calls.append(body)
        user = json.loads(body["messages"][1]["content"])
        value = {"title": "Truyền thông", "summary": "Truyền dữ liệu giữa các trạm.",
                 "keywords": ["mạng", "trạm", "dữ liệu"], "evidence_unit_ids": [1]}
        if "units" in user:
            value.update(start_unit=user["units"][0]["unit_id"], end_unit=user["units"][-1]["unit_id"])
            value = {"sections": [value]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(value)}}]})

    artifacts = IngestionArtifacts(tmp_path)
    settings = Settings(_env_file=None, artifacts_dir=tmp_path)
    document = NormalizedText(text="<!-- page 4 -->\n# Lời nói đầu\nTruyền dữ liệu giữa các trạm.",
                              metadata={"ingestion_job_id": "job-1"})
    for _ in range(2):
        client = JsonLLMClient(JsonLLMConfig("https://model.test/v1", "", "model"),
                               transport=httpx.MockTransport(handle), retry_delay=0)
        preparation = BookPreparation(settings=settings, client=client, artifacts=artifacts)
        try:
            result = await preparation.prepare(document)
        finally:
            await preparation.close()
    assert len(calls) == 2
    assert result.search_documents[0].source_text == "Truyền dữ liệu giữa các trạm."
    state = artifacts.semantic("job-1")
    assert state["state"] == "completed"
    assert state["processing_profile"] == "industrial_networks_llm_v1"
    assert "[1] Truyền dữ liệu" in state["numbered_text"]
    assert state["phases"]["chunk_enrichment"]["status"] == "completed"
    assert state["stats"]["cache_hits"] == 2
    assert state["phases"]["chunk_enrichment"]["cache_hits"] == 1


async def test_enrichment_disabled_is_explicit_ablation_not_fake_completion(tmp_path):
    def handle(request):
        user = json.loads(json.loads(request.content)["messages"][1]["content"])
        assert "units" in user
        value = {"sections": [{"start_unit": 1, "end_unit": len(user["units"]),
                 "title": "Truyền thông", "summary": "Truyền dữ liệu giữa các trạm.",
                 "keywords": ["mạng", "trạm", "dữ liệu"], "evidence_unit_ids": [1]}]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(value)}}]})

    client = JsonLLMClient(JsonLLMConfig("https://model.test/v1", "", "model"),
                           transport=httpx.MockTransport(handle), retry_delay=0)
    preparation = BookPreparation(
        settings=Settings(_env_file=None, artifacts_dir=tmp_path, book_enrichment_enabled=False),
        client=client, artifacts=IngestionArtifacts(tmp_path),
    )
    try:
        result = await preparation.prepare(NormalizedText(
            text="# Mục\nTruyền dữ liệu giữa các trạm.", metadata={"ingestion_job_id": "job-1"},
        ))
        assert all(doc.metadata["enrichment"]["status"] == "disabled" for doc in result.search_documents)
        assert all("Tóm tắt:" not in doc.search_text for doc in result.search_documents)
    finally:
        await preparation.close()


async def test_retry_rejects_changed_model_configuration_before_provider_call(tmp_path):
    artifacts = IngestionArtifacts(tmp_path)
    artifacts.semantic("job-1", {"fingerprint": "an-earlier-configuration"})
    client = JsonLLMClient(JsonLLMConfig("https://model.test/v1", "", "new-model"),
                           transport=httpx.MockTransport(lambda _: pytest.fail("must not call provider")))
    preparation = BookPreparation(settings=Settings(_env_file=None, artifacts_dir=tmp_path),
                                   client=client, artifacts=artifacts)
    try:
        with pytest.raises(ValueError, match="start a new ingestion"):
            await preparation.prepare(NormalizedText(text="Một câu.", metadata={"ingestion_job_id": "job-1"}))
    finally:
        await preparation.close()
