"""One benchmark case: run retrieval/QA once, then grade via Mistral LLM."""

from dataclasses import asdict
from time import perf_counter

from packages.modules.benchmark.domain import CaseResult
from packages.modules.benchmark.grading import GradeResult, RetrievalGradeResult
from packages.modules.chat.context import NO_INFORMATION, ChatRunCapture
from packages.observability import TelemetryStore


def _usage_sum(left, right):
    if left is None:
        return right
    if right is None:
        return left
    keys = set(left) & set(right)
    return {key: left[key] + right[key] for key in keys} or None


class BenchmarkCaseRunner:
    def __init__(self, *, retriever, chat, source_text: str = "", grader=None, telemetry=None):
        self.retriever = retriever
        self.chat = chat
        self.source_text = source_text
        self.grader = grader
        self.telemetry = telemetry or TelemetryStore(capacity=1000)

    async def run(self, case, config) -> CaseResult:
        started = perf_counter()
        capture = ChatRunCapture()
        result = CaseResult(
            case_id=case.id,
            state="running",
            question=case.question,
            difficulty=case.difficulty,
            type=case.type,
            needs_image=case.needs_image,
            hops=case.hops,
            gold=case.model_dump(include={"answer", "key_facts", "evidence", "pages", "section"}),
        )
        trace = None
        try:
            with self.telemetry.trace("benchmark_" + config.mode) as trace:
                if config.mode == "qa":
                    response = await self.chat.answer(
                        message=case.question,
                        top_k=config.retrieval.top_k,
                        top_n=config.retrieval.top_n,
                        mode=config.retrieval.mode,
                        capture=capture,
                    )
                    result.answer = response["answer"]
                    result.citations = response["citations"]
                    if "llm_calls" in response or "agentic_branch" in response or "followups" in response:
                        result.agentic = {
                            "branch": response.get("agentic_branch"),
                            "llm_calls": response.get("llm_calls", 0),
                            "followup_status": response.get("followup_status"),
                            "followups": response.get("followups", []),
                        }
                    if capture.retrieval_error:
                        result.error = {
                            "stage": "retrieval",
                            "type": capture.retrieval_error,
                            "detail": "retrieval_unavailable",
                        }
                else:
                    capture.retrieved_passages = await self.retriever.retrieve(
                        message=case.question,
                        top_k=config.retrieval.top_k,
                        top_n=config.retrieval.top_n,
                        mode=config.retrieval.mode,
                    )
                    capture.retrieval_completed = True
        except Exception as error:
            result.error = {
                "stage": "generation" if capture.generation_called else "retrieval",
                "type": type(error).__name__,
                "detail": str(error)[:800],
            }
        result.passages = [asdict(passage) for passage in capture.retrieved_passages]
        result.supplied_context = capture.supplied_context
        if trace is not None:
            exported = trace.export()
            result.timings = {
                "answer_ms": exported["total_ms"],
                "steps": exported["steps"],
                "trace_id": exported["trace_id"],
            }
            result.usage = (
                exported["usage"]
                if capture.generation_called
                else (
                    {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                    if config.mode == "qa"
                    else None
                )
            )

        grading_bundle = {}
        if capture.retrieval_completed and config.judge_enabled:
            if self.grader is None:
                result.error = {
                    "stage": "grading",
                    "type": "JudgeNotConfigured",
                    "detail": "LLM judge is enabled but no judge is configured",
                }
            else:
                grade_started = perf_counter()
                try:
                    r_grade = await self.grader.grade_retrieval(
                        case, passages=capture.retrieved_passages
                    )
                except Exception as error:
                    r_grade = RetrievalGradeResult(
                        error={"type": type(error).__name__, "detail": str(error)[:800]}
                    )
                result.timings["retrieval_grading_ms"] = round(
                    (perf_counter() - grade_started) * 1000, 3
                )
                grading_bundle["retrieval"] = asdict(r_grade)
                result.usage = _usage_sum(result.usage, r_grade.usage)
                if r_grade.error:
                    result.error = {"stage": "grading", **r_grade.error}
                else:
                    result.metrics["retrieval"] = {
                        "context_recall": r_grade.context_recall,
                        "context_precision": r_grade.context_precision,
                        "context_hit": r_grade.context_hit,
                        "mrr_at_k": r_grade.mrr_at_k,
                        "first_relevant_rank": r_grade.first_relevant_rank,
                        "k": config.retrieval.top_k,
                    }

        if config.mode == "qa" and result.answer and not result.error:
            exact_abstention = result.answer.strip() == NO_INFORMATION
            expected_unanswerable = case.type == "unanswerable"
            qa = {
                "correctness": None,
                "faithfulness": None,
                "canonical_abstention": exact_abstention,
                "correct_abstention": True if exact_abstention and expected_unanswerable else None,
                "false_abstention": True if exact_abstention and not expected_unanswerable else None,
                "abstention_method": "canonical_exact",
                "abstention_review_required": not exact_abstention,
            }
            if config.judge_enabled:
                if self.grader is None:
                    result.error = {
                        "stage": "grading",
                        "type": "JudgeNotConfigured",
                        "detail": "Semantic grading is enabled but no judge is configured",
                    }
                else:
                    grade_started = perf_counter()
                    try:
                        grade = await self.grader.grade(
                            case,
                            answer=result.answer,
                            supplied_context=capture.supplied_context,
                        )
                    except Exception as error:
                        grade = GradeResult(
                            error={"type": type(error).__name__, "detail": str(error)[:800]}
                        )
                    result.timings["grading_ms"] = round(
                        (perf_counter() - grade_started) * 1000, 3
                    )
                    grading_bundle["qa"] = asdict(grade)
                    result.usage = _usage_sum(result.usage, grade.usage)
                    if grade.error:
                        result.error = {"stage": "grading", **grade.error}
                    else:
                        qa.update(
                            correctness=grade.correctness,
                            faithfulness=grade.faithfulness,
                            correct_abstention=grade.abstention if expected_unanswerable else None,
                            false_abstention=grade.abstention if not expected_unanswerable else None,
                            abstention_method="semantic_judge",
                            abstention_review_required=False,
                        )
            result.metrics["qa"] = qa

        if grading_bundle:
            result.grading = grading_bundle
        result.state = "failed" if result.error else "completed"
        result.timings["total_ms"] = round((perf_counter() - started) * 1000, 3)
        return result
