import pytest

from packages.modules.benchmark.case_runner import BenchmarkCaseRunner
from packages.modules.benchmark.domain import BenchmarkRunConfig
from packages.modules.chat.context import ChatRunCapture
from packages.modules.chat.service import NO_INFORMATION, ChatService
from packages.modules.retrieval.domain.models import RetrievedPassage
from packages.observability import note
from tests.benchmark.test_evidence import make_case

SOURCE = "<!-- page 1 -->\nThông tin có ý nghĩa."


class Retriever:
    def __init__(self, passages=None, error=None):
        self.passages = [RetrievedPassage(
            chunk_id="c1", score=1, text="Thông tin có ý nghĩa.", heading_path=["Mục"],
            source_uri="local://book.md", metadata={"start_offset": 16, "end_offset": len(SOURCE)},
        )] if passages is None else passages
        self.error = error
        self.calls = []

    async def retrieve(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.passages


class Model:
    def __init__(self, answer="Thông tin có ý nghĩa. [1]", error=None):
        self.answer = answer
        self.error = error
        self.messages = []

    async def complete(self, *, messages):
        self.messages.append(messages)
        note("usage", {"total_tokens": 12})
        if self.error:
            raise self.error
        return self.answer


async def test_qa_uses_one_retrieval_and_captures_exact_generator_context_without_gold_leakage():
    retriever, model = Retriever(), Model()
    case = make_case(answer="PRIVATE GOLD", key_facts=["PRIVATE FACT"])
    runner = BenchmarkCaseRunner(retriever=retriever, chat=ChatService(retriever=retriever, model=model),
                                 source_text=SOURCE)
    result = await runner.run(case, BenchmarkRunConfig(
        dataset_id="dataset", mode="qa", retrieval={"mode": "sparse", "top_k": 3, "top_n": 20},
        judge_enabled=False,
    ))
    assert result.state == "completed"
    assert retriever.calls == [{"message": case.question, "top_k": 3, "top_n": 20, "mode": "sparse"}]
    assert result.supplied_context[0]["text"] == retriever.passages[0].text
    assert result.supplied_context[0]["text"] in model.messages[0][0]["content"]
    assert "PRIVATE GOLD" not in str(model.messages) and "PRIVATE FACT" not in str(model.messages)
    assert result.gold["answer"] == "PRIVATE GOLD"
    assert result.usage == {"total_tokens": 12}
    assert result.metrics["qa"]["correctness"] is None


async def test_capture_uses_post_clipping_sources_even_when_model_refuses():
    passages = [RetrievedPassage(chunk_id=str(i), score=1, text="x" * 9000, heading_path=[])
                for i in range(6)]
    retriever, model = Retriever(passages), Model(NO_INFORMATION)
    capture = ChatRunCapture()
    result = await ChatService(retriever=retriever, model=model).answer(message="test", capture=capture)
    assert len(capture.retrieved_passages) == 6
    assert [len(item["text"]) for item in capture.supplied_context] == [6000] * 4
    assert sum(len(item["text"]) for item in capture.supplied_context) == 24000
    assert result["citations"] == []
    assert len(capture.supplied_context) == 4


@pytest.mark.parametrize("case_type,metric", [("unanswerable", "correct_abstention"), ("fact", "false_abstention")])
async def test_canonical_abstention_is_scored_separately_from_quote_recall(case_type, metric):
    retriever, model = Retriever([]), Model()
    runner = BenchmarkCaseRunner(retriever=retriever, chat=ChatService(retriever=retriever, model=model),
                                 source_text=SOURCE)
    result = await runner.run(make_case(type=case_type), BenchmarkRunConfig(dataset_id="d", mode="qa", judge_enabled=False))
    assert result.answer == NO_INFORMATION
    assert result.metrics["qa"][metric] is True
    assert model.messages == []
    assert result.usage["total_tokens"] == 0


async def test_retrieval_unavailable_is_failure_not_correct_abstention():
    retriever, model = Retriever(error=RuntimeError("offline")), Model()
    result = await BenchmarkCaseRunner(
        retriever=retriever, chat=ChatService(retriever=retriever, model=model), source_text=SOURCE,
    ).run(make_case(type="unanswerable"), BenchmarkRunConfig(dataset_id="d", mode="qa", judge_enabled=False))
    assert result.state == "failed" and result.error["stage"] == "retrieval"
    assert result.metrics.get("qa", {}).get("correct_abstention") is None


async def test_model_failure_preserves_retrieved_context_and_valid_retrieval_metrics():
    class OkJudge:
        async def grade_retrieval(self, *args, **kwargs):
            from packages.modules.benchmark.grading import RetrievalGradeResult
            return RetrievalGradeResult(context_recall=1.0, context_precision=1.0, context_hit=True, mrr_at_k=1.0, first_relevant_rank=1)

    retriever, model = Retriever(), Model(error=RuntimeError("model failed"))
    result = await BenchmarkCaseRunner(
        retriever=retriever, chat=ChatService(retriever=retriever, model=model), source_text=SOURCE, grader=OkJudge(),
    ).run(make_case(), BenchmarkRunConfig(dataset_id="d", mode="qa", judge_enabled=True))
    assert result.state == "failed" and result.error["stage"] == "generation"
    assert result.passages and result.supplied_context
    assert result.metrics["retrieval"]["context_recall"] == 1.0


async def test_judge_failure_does_not_discard_answer_or_valid_retrieval():
    class FailedJudge:
        async def grade_retrieval(self, *args, **kwargs):
            from packages.modules.benchmark.grading import RetrievalGradeResult
            return RetrievalGradeResult(context_recall=1.0, context_precision=1.0, context_hit=True, mrr_at_k=1.0, first_relevant_rank=1)

        async def grade(self, *args, **kwargs):
            raise RuntimeError("judge offline")

    retriever, model = Retriever(), Model()
    result = await BenchmarkCaseRunner(
        retriever=retriever, chat=ChatService(retriever=retriever, model=model),
        source_text=SOURCE, grader=FailedJudge(),
    ).run(make_case(), BenchmarkRunConfig(dataset_id="d", mode="qa", judge_enabled=True))
    assert result.state == "failed" and result.error["stage"] == "grading"
    assert result.answer and result.passages
    assert result.metrics["retrieval"]["context_recall"] == 1.0
    assert result.metrics["qa"]["correctness"] is None
