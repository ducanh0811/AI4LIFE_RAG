import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from packages.llm_json import JsonLLMClient, JsonLLMConfig
from packages.modules.benchmark.config import BenchmarkSettings
from packages.modules.benchmark.domain import BenchmarkRunConfig
from packages.modules.benchmark.grading import SemanticGrader
from tests.benchmark.test_evidence import make_case


def grade_output(**overrides):
    return {"correctness": 1.0, "faithfulness": 1.0, "abstention": False,
            "reason": "Câu trả lời có nguồn.", "facts": [{"index": 0, "verdict": "supported",
            "reason": "Nguồn 1 hỗ trợ.", "evidence_indices": [1]}], **overrides}


def test_judge_settings_can_use_independent_model_and_retrieval_only_cannot_enable_judge():
    shared = SimpleNamespace(llm_base_url="https://shared.test/v1", llm_model="shared-model",
                             llm_api_key="key", llm_timeout_seconds=90, llm_max_tokens=4096)
    config = BenchmarkSettings(_env_file=None, benchmark_judge_model="independent-judge").json_judge_config(shared)
    assert config.model == "independent-judge" and config.base_url == shared.llm_base_url
    with pytest.raises(ValidationError, match="QA"):
        BenchmarkRunConfig(dataset_id="dataset", mode="retrieval", judge_enabled=True)


async def test_judge_sees_gold_after_answer_and_only_the_actual_supplied_context():
    seen = []

    def handle(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(grade_output())}}]})

    client = JsonLLMClient(JsonLLMConfig("https://judge.test/v1", "", "independent-model"),
                           transport=httpx.MockTransport(handle), retry_delay=0)
    try:
        result = await SemanticGrader(client=client).grade(
            make_case(), answer="Thông tin có ý nghĩa. [1]",
            supplied_context=[{"index": 1, "text": "Thông tin có ý nghĩa."}],
        )
        assert result.correctness == result.faithfulness == 1
        assert result.model == "independent-model" and result.error is None
        payload = json.loads(seen[0]["messages"][1]["content"])
        assert payload["gold_answer"] == "Một câu trả lời."
        assert payload["supplied_context"] == [{"index": 1, "text": "Thông tin có ý nghĩa."}]
    finally:
        await client.close()


async def test_invalid_judge_output_is_unknown_after_bounded_retries():
    calls = []

    def handle(request):
        calls.append(request)
        value = grade_output(faithfulness=2, facts=[])
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(value)}}]})

    client = JsonLLMClient(JsonLLMConfig("https://judge.test/v1", "", "judge"),
                           transport=httpx.MockTransport(handle), retry_delay=0)
    try:
        result = await SemanticGrader(client=client).grade(make_case(), answer="Answer", supplied_context=[])
        assert result.correctness is None and result.faithfulness is None
        assert result.error and len(calls) == 2
    finally:
        await client.close()


async def test_judge_cannot_cite_sources_that_were_not_supplied():
    def handle(request):
        value = grade_output(facts=[{"index": 0, "verdict": "supported", "reason": "Claim",
                                    "evidence_indices": [999]}])
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(value)}}]})

    client = JsonLLMClient(JsonLLMConfig("https://judge.test/v1", "", "judge"),
                           transport=httpx.MockTransport(handle), retry_delay=0)
    try:
        result = await SemanticGrader(client=client).grade(
            make_case(), answer="Answer", supplied_context=[{"index": 1, "text": "Source"}],
        )
        assert result.error and result.correctness is None
    finally:
        await client.close()
