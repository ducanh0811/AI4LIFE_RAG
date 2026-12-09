import json

import httpx

from packages.modules.benchmark.config import BenchmarkSettings
from packages.modules.benchmark.domain import BenchmarkRunConfig
from packages.modules.benchmark.grading import MistralJudgeClient, SemanticGrader
from tests.benchmark.test_evidence import make_case


def grade_output(**overrides):
    return {"correctness": 1.0, "faithfulness": 1.0, "abstention": False,
            "reason": "Câu trả lời có nguồn.", "facts": [{"index": 0, "verdict": "supported",
            "reason": "Nguồn 1 hỗ trợ.", "evidence_indices": [1]}], **overrides}


def tool_call_response(value, model="judge"):
    return httpx.Response(200, json={
        "id": "resp-1", "object": "chat.completion", "model": model, "created": 0,
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        "choices": [{
            "index": 0, "finish_reason": "tool_calls",
            "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "submit_qa_grade", "arguments": json.dumps(value)},
                }],
            },
        }],
    })


def make_judge_client(handle):
    return MistralJudgeClient(
        api_key="test-key", model="judge",
        async_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )


def test_judge_settings_use_deepseek_key_and_allow_judge_in_retrieval_mode():
    settings = BenchmarkSettings(_env_file=None, deepseek_api_key="mstr-test", benchmark_judge_model="mistral-large-latest")
    assert settings.mistral_judge_model == "mistral-large-latest"
    assert settings.mistral_judge_api_key == "mstr-test"
    default_settings = BenchmarkSettings(_env_file=None, deepseek_api_key="mstr-test")
    assert default_settings.mistral_judge_model == "mistral-small-latest"
    cfg = BenchmarkRunConfig(dataset_id="dataset", mode="retrieval", judge_enabled=True)
    assert cfg.judge_enabled is True


async def test_judge_sees_gold_after_answer_and_only_the_actual_supplied_context():
    seen = []

    def handle(request):
        seen.append(json.loads(request.content))
        return tool_call_response(grade_output(), model="independent-model")

    client = make_judge_client(handle)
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
        assert seen[0]["tool_choice"] != "auto"
        assert seen[0]["tool_choice"]["function"]["name"] == "submit_qa_grade"
    finally:
        await client.close()


async def test_invalid_judge_output_is_unknown_after_bounded_retries():
    calls = []

    def handle(request):
        calls.append(request)
        value = grade_output(faithfulness=2, facts=[])
        return tool_call_response(value)

    client = make_judge_client(handle)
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
        return tool_call_response(value)

    client = make_judge_client(handle)
    try:
        result = await SemanticGrader(client=client).grade(
            make_case(), answer="Answer", supplied_context=[{"index": 1, "text": "Source"}],
        )
        assert result.error and result.correctness is None
    finally:
        await client.close()
