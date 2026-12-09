from packages.modules.benchmark.grading import RetrievalGradeOutput, SemanticGrader
from packages.modules.benchmark.metrics import METRIC_VERSION, aggregate
from packages.modules.retrieval.domain.models import RetrievedPassage
from tests.benchmark.test_evidence import make_case


class FakeRetrievalJudgeClient:
    def __init__(self, output):
        self.output = output
        self.model = "mistral-small-latest"
        self.calls = 0

    async def complete_json(self, *, messages, schema, validator=None):
        self.calls += 1
        parsed = schema.model_validate(self.output)
        if validator is not None:
            validator(parsed)
        from packages.modules.benchmark.grading import JsonCompletion

        return JsonCompletion(value=parsed, model=self.model, usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})


async def test_llm_retrieval_grader_scores_context_recall_precision_and_mrr():
    client = FakeRetrievalJudgeClient(
        {
            "context_recall": 0.75,
            "context_precision": 0.5,
            "context_hit": True,
            "first_relevant_rank": 2,
            "reason": "Đoạn 2 chứa thông tin chính.",
        }
    )
    grader = SemanticGrader(client=client)
    passages = [
        RetrievedPassage(chunk_id="c1", score=0.9, text="Nhiễu", heading_path=[], metadata={"pages": [1]}),
        RetrievedPassage(chunk_id="c2", score=0.8, text="Thông tin có ý nghĩa.", heading_path=[], metadata={"pages": [1]}),
    ]
    result = await grader.grade_retrieval(make_case(), passages=passages)
    assert result.context_recall == 0.75
    assert result.context_precision == 0.5
    assert result.context_hit is True
    assert result.mrr_at_k == 0.5
    assert result.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


async def test_llm_retrieval_grader_skips_unanswerable_without_calling_llm():
    client = FakeRetrievalJudgeClient({})
    grader = SemanticGrader(client=client)
    passages = [RetrievedPassage(chunk_id="c1", score=0.9, text="Text", heading_path=[], metadata={"pages": [1]})]
    result = await grader.grade_retrieval(make_case(type="unanswerable"), passages=passages)
    assert client.calls == 0
    assert result.context_recall is None
    assert result.context_hit is None
    assert result.mrr_at_k is None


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
