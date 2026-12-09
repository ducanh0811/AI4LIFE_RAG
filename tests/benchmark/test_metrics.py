import json

import httpx

from packages.modules.benchmark.grading import (
    FactCoverageAssessment,
    JsonCompletion,
    MistralJudgeClient,
    PassageRelevanceAssessment,
    SemanticGrader,
)
from packages.modules.benchmark.metrics import METRIC_VERSION, aggregate
from packages.modules.retrieval.domain.models import RetrievedPassage
from tests.benchmark.test_evidence import make_case


class FakeRetrievalJudgeClient:
    def __init__(self, facts, passages):
        self.facts = facts
        self.passages = passages
        self.model = "mistral-small-latest"
        self.calls = 0

    async def complete_tool(self, *, messages, tools, tool_choice, schemas, parallel_tool_calls=False, validator=None):
        self.calls += 1
        parsed = [("assess_fact_coverage", FactCoverageAssessment.model_validate(f)) for f in self.facts]
        parsed += [("assess_passage_relevance", PassageRelevanceAssessment.model_validate(p)) for p in self.passages]
        if validator is not None:
            validator(parsed)
        return JsonCompletion(value=parsed, model=self.model, usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})


def make_passages(count):
    return [
        RetrievedPassage(chunk_id=f"c{i}", score=1.0 - i / 10, text=f"Đoạn {i}", heading_path=[], metadata={"pages": [1]})
        for i in range(1, count + 1)
    ]


async def test_llm_retrieval_grader_scores_context_recall_precision_and_mrr_from_item_level_calls():
    facts = [
        {"index": 0, "verdict": "supported", "reason": "Khớp.", "evidence_passage_ranks": [2]},
        {"index": 1, "verdict": "supported", "reason": "Khớp.", "evidence_passage_ranks": [2]},
        {"index": 2, "verdict": "supported", "reason": "Khớp.", "evidence_passage_ranks": [2]},
        {"index": 3, "verdict": "missing", "reason": "Không thấy."},
    ]
    passages = [
        {"rank": 1, "relevant": False, "reason": "Nhiễu."},
        {"rank": 2, "relevant": True, "reason": "Có thông tin chính."},
    ]
    client = FakeRetrievalJudgeClient(facts, passages)
    grader = SemanticGrader(client=client)
    case = make_case(key_facts=["Ý 1", "Ý 2", "Ý 3", "Ý 4"])
    result = await grader.grade_retrieval(case, passages=make_passages(2))
    assert result.context_recall == 0.75
    assert result.context_precision == 0.5
    assert result.context_hit is True
    assert result.first_relevant_rank == 2
    assert result.mrr_at_k == 0.5
    assert result.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    assert result.error is None


async def test_llm_retrieval_grader_skips_unanswerable_without_calling_llm():
    client = FakeRetrievalJudgeClient([], [])
    grader = SemanticGrader(client=client)
    result = await grader.grade_retrieval(make_case(type="unanswerable"), passages=make_passages(1))
    assert client.calls == 0
    assert result.context_recall is None
    assert result.context_hit is None
    assert result.mrr_at_k is None


async def test_context_hit_and_first_relevant_rank_stay_consistent_when_no_passage_is_relevant():
    facts = [{"index": 0, "verdict": "missing", "reason": "Không thấy."}]
    passages = [{"rank": 1, "relevant": False, "reason": "Không liên quan."}]
    client = FakeRetrievalJudgeClient(facts, passages)
    grader = SemanticGrader(client=client)
    result = await grader.grade_retrieval(make_case(), passages=make_passages(1))
    assert result.context_hit is False
    assert result.first_relevant_rank is None
    assert result.mrr_at_k == 0.0


def _tool_call_response(fact_calls, passage_calls):
    tool_calls = [
        {"id": f"fact_{f['index']}", "type": "function",
         "function": {"name": "assess_fact_coverage", "arguments": json.dumps(f)}}
        for f in fact_calls
    ] + [
        {"id": f"passage_{p['rank']}", "type": "function",
         "function": {"name": "assess_passage_relevance", "arguments": json.dumps(p)}}
        for p in passage_calls
    ]
    return httpx.Response(200, json={
        "id": "resp-1", "object": "chat.completion", "model": "judge", "created": 0,
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        "choices": [{
            "index": 0, "finish_reason": "tool_calls",
            "message": {"role": "assistant", "content": None, "tool_calls": tool_calls},
        }],
    })


async def test_missing_passage_rank_triggers_retry_then_succeeds():
    calls = []
    complete_fact = [{"index": 0, "verdict": "supported", "reason": "Khớp.", "evidence_passage_ranks": [1]}]
    complete_passages = [{"rank": 1, "relevant": True, "reason": "Có thông tin."}]

    def handle(request):
        calls.append(request)
        if len(calls) == 1:
            return _tool_call_response(complete_fact, [])  # missing passage rank 1
        return _tool_call_response(complete_fact, complete_passages)

    client = MistralJudgeClient(
        api_key="test-key", model="judge",
        async_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )
    try:
        grader = SemanticGrader(client=client)
        result = await grader.grade_retrieval(make_case(), passages=make_passages(1))
        assert len(calls) == 2
        assert result.error is None
        assert result.context_recall == 1.0
        assert result.context_precision == 1.0
    finally:
        await client.close()


async def test_duplicate_fact_index_is_rejected_after_bounded_retries():
    duplicate_facts = [
        {"index": 0, "verdict": "supported", "reason": "Khớp.", "evidence_passage_ranks": [1]},
        {"index": 0, "verdict": "supported", "reason": "Khớp.", "evidence_passage_ranks": [1]},
    ]
    passages = [{"rank": 1, "relevant": True, "reason": "Có thông tin."}]
    calls = []

    def handle(request):
        calls.append(request)
        return _tool_call_response(duplicate_facts, passages)

    client = MistralJudgeClient(
        api_key="test-key", model="judge",
        async_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )
    try:
        grader = SemanticGrader(client=client)
        result = await grader.grade_retrieval(make_case(), passages=make_passages(1))
        assert len(calls) == 2
        assert result.error is not None
        assert result.context_recall is None
    finally:
        await client.close()


def test_aggregate_excludes_unknown_scores_and_reports_groups_and_latency_samples():
    results = [
        {
            "case_id": "1",
            "state": "completed",
            "difficulty": "easy",
            "type": "fact",
            "needs_image": False,
            "hops": 1,
            "metrics": {"retrieval": {"context_recall": 0.5, "mrr_at_k": 1.0}},
            "timings": {"total_ms": 100},
            "usage": None,
        },
        {
            "case_id": "2",
            "state": "completed",
            "difficulty": "hard",
            "type": "unanswerable",
            "needs_image": False,
            "hops": 2,
            "metrics": {"retrieval": {"context_recall": None}},
            "timings": {"total_ms": 300},
            "usage": None,
        },
        {
            "case_id": "3",
            "state": "failed",
            "difficulty": "hard",
            "type": "fact",
            "needs_image": False,
            "hops": 1,
            "metrics": {},
            "timings": {},
            "usage": None,
        },
    ]
    result = aggregate(results)
    assert result["metric_version"] == METRIC_VERSION
    assert result["metrics"]["context_recall"] == {"mean": 0.5, "scored": 1}
    assert result["metrics"]["mrr_at_k"] == {"mean": 1.0, "scored": 1}
    assert result["scored_case_ids"]["context_recall"] == ["1"]
    assert result["scored_case_ids"]["correctness"] == []
    assert result["counts"]["failed"] == 1
    assert result["latency_ms"] == {"p50": 100, "p95": 300, "sample_count": 2}
    assert result["usage"] is None


def test_usage_fields_missing_from_one_case_are_not_assumed_zero():
    results = [
        {"state": "completed", "metrics": {}, "timings": {}, "usage": {"total_tokens": 10, "prompt_tokens": 7}},
        {"state": "completed", "metrics": {}, "timings": {}, "usage": {"total_tokens": 20}},
    ]
    assert aggregate(results)["usage"] == {"total_tokens": 30}
