"""Core Agentic RAG orchestration and drop-in chat/benchmark service adapter."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import httpx
from pydantic import ValidationError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from packages.modules.chat.context import NO_INFORMATION, RETRIEVAL_UNAVAILABLE, ChatRunCapture
from packages.modules.chat.model import ChatOutputLimitError
from packages.modules.retrieval.domain.models import RetrievedPassage
from packages.observability import note, stage

from .calculator import (
    MAX_EXPRESSION_LENGTH,
    CalculationError,
    CalculationResult,
    calculate_with_values,
    needs_calculation,
)
from .context import Context, pack_context
from .mcq import (
    extract_selected_option,
    is_unanswerable_option,
    match_numeric_option,
    normalize_choice_letter,
    resolve_mcq_input,
)
from .prompts import build_decision_messages, build_final_messages
from .schemas import AnswerMode, Decision, FinalAnswer, Question

Search = Callable[[str], Awaitable[Sequence[RetrievedPassage]]]
Expand = Callable[[RetrievedPassage], Awaitable[Sequence[RetrievedPassage]]]
Complete = Callable[[list[dict[str, str]]], Awaitable[str]]

_EVIDENCE_ID_LIST = r"E\d+(?:\s*(?:,|;|và|&|[-–])\s*E\d+)*"
_PAREN_EVIDENCE_RE = re.compile(
    rf"\s*[\(\[]\s*(?:(?:theo|xem|từ|nguồn|đoạn|bằng\s+chứng|dựa\s+(?:trên|vào))\s+)?{_EVIDENCE_ID_LIST}\s*[\)\]]",
    re.IGNORECASE,
)
_SENTENCE_EVIDENCE_RE = re.compile(
    rf"(^|[.!?]\s+)(?:Theo|Dựa\s+(?:trên|vào)|Căn\s+cứ(?:\s+vào)?|Từ|Tại)\s+"
    rf"(?:đoạn\s+|tài\s+liệu\s+|bằng\s+chứng\s+)?{_EVIDENCE_ID_LIST}\s*[,:\-–]?\s*",
    re.IGNORECASE,
)
_INLINE_EVIDENCE_RE = re.compile(
    rf"(?:\s*,\s*|\s+)(?:theo|dựa\s+(?:trên|vào)|căn\s+cứ(?:\s+vào)?|từ|tại)\s+"
    rf"(?:đoạn\s+|tài\s+liệu\s+|bằng\s+chứng\s+)?{_EVIDENCE_ID_LIST}(?=\s*[,.;:)\n]|$)",
    re.IGNORECASE,
)


def _strip_evidence_id_mentions(text: str) -> str:
    """Remove leaked internal evidence IDs (e.g. 'Theo E1, ...', '(E1, E2)') from user-facing explanations."""
    cleaned = _PAREN_EVIDENCE_RE.sub("", text)
    sentence_lead_removed = False

    def _replace_sentence_lead(match: re.Match[str]) -> str:
        nonlocal sentence_lead_removed
        sentence_lead_removed = True
        return match.group(1)

    cleaned = _SENTENCE_EVIDENCE_RE.sub(_replace_sentence_lead, cleaned)
    cleaned = _INLINE_EVIDENCE_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    if not cleaned:
        return text
    if sentence_lead_removed:
        cleaned = re.sub(
            r"(^|[.!?]\s+)([a-zà-ỹ])",
            lambda m: m.group(1) + m.group(2).upper(),
            cleaned,
        )
    return cleaned


class AgenticRAG:
    """Bounded multi-step Agentic RAG (max_steps=2 Decision turns + FinalAnswer)."""

    def __init__(
        self,
        *,
        search: Search,
        expand: Expand,
        complete: Complete,
        wider_search: Search | None = None,
        complete_thinking: Complete | None = None,
        fallback_complete: Complete | None = None,
        context_chars: int = 24000,
        agent_enabled: bool = True,
        max_steps: int = 2,
        final_answer_retries: int = 1,
        enforce_calculation_gate: bool = True,
    ):
        if context_chars < 100:
            raise ValueError("context_chars must be at least 100")
        if max_steps < 0:
            raise ValueError("max_steps must not be negative")
        if final_answer_retries < 0:
            raise ValueError("final_answer_retries must not be negative")
        self.search = search
        self.wider_search = wider_search or search
        self.expand = expand
        self.complete = complete
        self.complete_thinking = complete_thinking
        self.fallback_complete = fallback_complete
        self.context_chars = context_chars
        self.agent_enabled = agent_enabled
        self.max_steps = max_steps
        self.final_answer_retries = final_answer_retries
        self.enforce_calculation_gate = enforce_calculation_gate

    async def answer(
        self,
        question: Question,
        *,
        capture: ChatRunCapture | None = None,
        search_query: str | None = None,
        initial_expression: str | None = None,
        include_reason: bool = False,
    ) -> dict[str, Any]:
        retrieval_query, resolved_options = resolve_mcq_input(
            question.question,
            question.options,
        )
        multiple = question.answer_mode == "multiple"
        if multiple and not resolved_options:
            raise ValueError("Multiple-choice questions require at least two options")
        multiple_options = resolved_options if multiple else None
        query = search_query or retrieval_query
        initial = []
        if initial_expression is None:
            with stage("retrieval"):
                initial = list(await self.search(query))
        if capture is not None:
            capture.retrieval_completed = True
            capture.retrieved_passages = list(initial)

        all_passages = list(initial)
        with stage("context"):
            context = pack_context(all_passages, self.context_chars)
        followup = None
        followup_status = None
        followups: list[dict[str, Any]] = []
        prompt_actions: list[dict[str, Any]] = []
        calculations: list[dict[str, Any]] = []
        numeric_calculations: list[CalculationResult] = []
        answer: FinalAnswer | None = None
        llm_calls = 0
        seen_queries = {tuple(query.casefold().split())} if initial_expression is None else set()
        seen_expressions: set[str] = set()
        expanded_chunks: set[str] = set()
        requires_calc = self.enforce_calculation_gate and needs_calculation(retrieval_query)
        wants_hex = bool(re.search(r"\b(hex|thập lục phân|hệ\s*16)\b", retrieval_query, re.IGNORECASE))
        wants_crc = bool(re.search(r"\b(crc|đa thức\s+phát|checksum)\b", retrieval_query, re.IGNORECASE))
        calc_gate_prompted = False
        gate_fallback_answer: FinalAnswer | None = None
        unanswerable_fallback: FinalAnswer | None = None
        recover_evidence = False

        if self.agent_enabled:
            next_step = 0
            step_limit = self.max_steps
            calc_error_bonus_used = False
            while next_step < step_limit:
                step = next_step
                next_step += 1
                if step == 0 and initial_expression is not None:
                    raw = Decision(action="calculate", expression=initial_expression).model_dump_json()
                else:
                    messages = build_decision_messages(
                        retrieval_query,
                        context,
                        previous_actions=prompt_actions or None,
                        calculations=calculations or None,
                        options=resolved_options,
                        multiple=multiple,
                        recover_evidence=recover_evidence,
                        explain=question.explain,
                        include_reason=include_reason,
                    )
                    if capture is not None:
                        capture.generation_called = True
                        capture.messages = [dict(item) for item in messages]
                    # Layer 3 (Selective Thinking): activate ONLY when BOTH Layer 2 (requires_calc)
                    # and Layer 1 (calculate_gate intercepted or a calculate attempt errored) engaged.
                    use_thinking = bool(
                        self.complete_thinking is not None
                        and requires_calc
                        and not calculations
                        and (
                            calc_gate_prompted
                            or any(
                                item.get("action") == "calculate" and item.get("status") == "error"
                                for item in followups
                            )
                        )
                    )
                    completer = self.complete_thinking if use_thinking else self.complete
                    with stage("llm"):
                        llm_calls += 1
                        try:
                            raw = await completer(messages)
                        except ChatOutputLimitError:
                            if gate_fallback_answer is not None:
                                answer = gate_fallback_answer
                                followup_status = "gate_fallback"
                                break
                            followup_status = "output_limit"
                            if not recover_evidence:
                                break
                            raw = ""

                step_followup: dict[str, Any] | None = None
                anchor: RetrievedPassage | None = None
                gate_intercepted = False
                try:
                    decision = Decision.model_validate_json(raw)
                    if recover_evidence and decision.action not in {"expand", "search_again"}:
                        raise ValueError("Evidence recovery requires a retrieval action")
                    if decision.action == "answer":
                        candidate = self._validate_answer(
                            FinalAnswer(
                                answer=decision.answer,
                                evidence_ids=decision.evidence_ids,
                                selected_option=decision.selected_option,
                                selected_options=decision.selected_options,
                            ),
                            context,
                            multiple_options,
                        )
                        if step == 0 and self.max_steps > 1 and self._needs_evidence(
                            candidate, resolved_options, multiple
                        ):
                            if resolved_options and not multiple and not candidate.evidence_ids:
                                cand_opt = extract_selected_option(
                                    candidate.selected_option, candidate.answer, resolved_options
                                )
                                if cand_opt and is_unanswerable_option(resolved_options[cand_opt]):
                                    unanswerable_fallback = candidate.model_copy(
                                        update={"selected_option": cand_opt}
                                    )
                            recover_evidence = True
                            continue
                        if requires_calc and not calculations and not calc_gate_prompted and step < step_limit - 1:
                            calc_gate_prompted = True
                            gate_intercepted = True
                            gate_fallback_answer = candidate
                        else:
                            answer = candidate
                            break
                    elif decision.action == "search_again":
                        query = decision.query or ""
                        normalized_query = tuple(query.casefold().split())
                        if query and len(query) <= 512 and normalized_query not in seen_queries:
                            seen_queries.add(normalized_query)
                            step_followup = {"action": "search_again", "query": query}
                    elif decision.action == "calculate":
                        expr = (decision.expression or "").strip()
                        expr_key = " ".join(expr.split())
                        if expr and len(expr) <= MAX_EXPRESSION_LENGTH and expr_key not in seen_expressions:
                            seen_expressions.add(expr_key)
                            step_followup = {"action": "calculate", "expression": expr}
                    elif decision.chunk_id in context.passages:
                        anchor = context.passages[decision.chunk_id]
                        if anchor.chunk_id not in expanded_chunks:
                            expanded_chunks.add(anchor.chunk_id)
                            step_followup = {"action": "expand", "chunk_id": anchor.chunk_id}
                except (ValidationError, ValueError):
                    decision = None

                if gate_intercepted:
                    gate_note = (
                        "Chưa gọi `calculate`. Hãy trả JSON `{\"action\":\"calculate\",\"expression\":\"crc_mod2('data_bits','poly_bits')\"}` (KHÔNG viết vòng lặp)."
                        if wants_crc
                        else "Chưa gọi `calculate`. Hãy trả JSON `{\"action\":\"calculate\",\"expression\":\"...\"}` bằng biểu thức toán học Python ngắn gọn."
                    )
                    prompt_actions.append(
                        {
                            "action": "calculate_gate",
                            "status": "required",
                            "note": gate_note,
                        }
                    )
                    continue

                if step_followup is None and recover_evidence:
                    step_followup = {"action": "search_again", "query": retrieval_query, "widened": True}
                if step_followup is None:
                    followup_status = "invalid_decision"
                    break

                followup = step_followup
                if step_followup["action"] == "calculate":
                    with stage("calculate"):
                        try:
                            calculation = calculate_with_values(step_followup["expression"])
                            calc_value = calculation.text
                            if wants_hex and re.fullmatch(r"\d+", calc_value):
                                calc_value = f"{calc_value} (hex: 0x{format(int(calc_value), 'X')})"
                            step_status = "ok"
                            calc_entry = {
                                "expression": step_followup["expression"],
                                "result": calc_value,
                            }
                            calculations.append(calc_entry)
                            numeric_calculations.append(calculation)
                            record = {**step_followup, "result": calc_value, "status": step_status}
                        except CalculationError as exc:
                            step_status = "error"
                            err_msg = str(exc)
                            if wants_crc:
                                err_msg += " — Dùng duy nhất hàm crc_mod2('data_bits', 'poly_bits'), không viết vòng lặp."
                            record = {**step_followup, "error": err_msg, "status": step_status}
                            if (
                                not calc_error_bonus_used
                                and not calculations
                                and step == step_limit - 1
                                and (calc_gate_prompted or self.max_steps >= 2)
                            ):
                                calc_error_bonus_used = True
                                step_limit += 1
                    followup_status = step_status
                    followups.append(record)
                    prompt_actions.append(record)
                    if initial_expression is not None and step == 0:
                        if calculations:
                            break
                        with stage("retrieval"):
                            all_passages = list(await self.search(query))
                        seen_queries.add(tuple(query.casefold().split()))
                        context = pack_context(all_passages, self.context_chars)
                    continue

                if step_followup["action"] == "expand":
                    assert anchor is not None
                    with stage("expand"):
                        extra = list(await self.expand(anchor))
                else:
                    with stage("retrieval"):
                        search = self.wider_search if step_followup.get("widened") else self.search
                        extra = list(await search(step_followup["query"]))

                step_status = "ok" if extra else "empty"
                followup_status = step_status
                followups.append({**step_followup, "status": step_status})
                if step_followup["action"] == "expand" and anchor is not None:
                    action_summary: dict[str, Any] = {"action": "expand", "status": step_status}
                    if title := anchor.metadata.get("title"):
                        action_summary["title"] = title
                    if anchor.heading_path:
                        action_summary["heading"] = anchor.heading_path
                    prompt_actions.append(action_summary)
                else:
                    prompt_actions.append({**step_followup, "status": step_status})

                if not extra:
                    break

                if step_followup["action"] == "expand" and anchor is not None:
                    cluster = self._ordered_cluster(anchor, extra)
                    all_passages = cluster + all_passages
                else:
                    first = next(iter(context.passages.values()), None)
                    all_passages = ([first] if first is not None else []) + extra + all_passages
                context = pack_context(all_passages, self.context_chars)
                if recover_evidence:
                    break

        if answer is None:
            answer, final_calls = await self._complete_final(
                retrieval_query,
                context,
                calculations=calculations or None,
                options=resolved_options,
                multiple=multiple,
                capture=capture,
                allow_calculation_only=initial_expression is not None and not context.passages,
                explain=question.explain,
                use_fallback=followup_status == "output_limit",
            )
            llm_calls += final_calls

        selected_option = None if multiple else extract_selected_option(
            answer.selected_option, answer.answer, resolved_options
        )
        if not multiple and resolved_options and len(numeric_calculations) == 1:
            numeric_option = match_numeric_option(retrieval_query, resolved_options, numeric_calculations[0])
            if numeric_option is not None and numeric_option != selected_option:
                selected_option = numeric_option
                answer = answer.model_copy(update={
                    "selected_option": numeric_option,
                    "answer": (
                        f"{numeric_option}. {resolved_options[numeric_option]}. "
                        f"Kết quả tính: {numeric_calculations[0].text}."
                        if question.explain else f"{numeric_option}. {resolved_options[numeric_option]}"
                    ),
                })

        # Normalize empty evidence to canonical NO_INFORMATION for open-ended QA,
        # while preserving MCQ selection only when an unanswerable option was chosen
        # (or backed by verified calculations) and preventing ungrounded guesses from replacing it.
        if not multiple and not answer.evidence_ids and not (initial_expression is not None and calculations):
            if resolved_options and selected_option and is_unanswerable_option(resolved_options[selected_option]):
                mcq_text = answer.answer or f"{selected_option}. {resolved_options[selected_option]}"
                answer = FinalAnswer(
                    answer=mcq_text,
                    evidence_ids=[],
                    selected_option=selected_option,
                )
            elif resolved_options and selected_option and calculations and unanswerable_fallback is None:
                mcq_text = answer.answer or f"{selected_option}. {resolved_options[selected_option]}"
                answer = FinalAnswer(
                    answer=mcq_text,
                    evidence_ids=[],
                    selected_option=selected_option,
                )
            elif resolved_options and unanswerable_fallback is not None:
                selected_option = unanswerable_fallback.selected_option
                mcq_text = (
                    unanswerable_fallback.answer
                    or (f"{selected_option}. {resolved_options[selected_option]}" if selected_option else NO_INFORMATION)
                )
                answer = FinalAnswer(
                    answer=mcq_text,
                    evidence_ids=[],
                    selected_option=selected_option,
                )
            elif resolved_options and (
                unanswerable_opt := next(
                    (key for key, text in resolved_options.items() if is_unanswerable_option(text)),
                    None,
                )
            ):
                selected_option = unanswerable_opt
                answer = FinalAnswer(
                    answer=f"{unanswerable_opt}. {resolved_options[unanswerable_opt]}",
                    evidence_ids=[],
                    selected_option=unanswerable_opt,
                )
            else:
                selected_option = None
                answer = FinalAnswer(
                    answer=NO_INFORMATION,
                    evidence_ids=[],
                    selected_option=None,
                )

        # Keep abstentions canonical, and enforce answer-only output unless requested.
        if multiple and not answer.selected_options:
            answer = answer.model_copy(update={"answer": NO_INFORMATION})
        elif multiple and not question.explain:
            answer = answer.model_copy(update={
                "answer": ", ".join(answer.selected_options) if answer.selected_options else NO_INFORMATION,
            })
        elif resolved_options and selected_option and not question.explain:
            answer = answer.model_copy(update={"answer": selected_option})
        elif question.explain and answer.answer != NO_INFORMATION:
            answer = answer.model_copy(update={"answer": _strip_evidence_id_mentions(answer.answer)})

        if capture is not None:
            # Reflect final context passages (including chunks added by expand / search_again).
            capture.retrieved_passages = list(context.passages.values())
            capture.supplied_context = [
                {
                    "index": idx,
                    "chunk_id": passage.chunk_id,
                    "source_uri": passage.source_uri,
                    "text": item["text"],
                }
                for idx, (item, passage) in enumerate(
                    zip(context.prompt_items, context.passages.values(), strict=True), start=1
                )
            ]

        evidence = [self._source(context.passages[key]) for key in answer.evidence_ids]
        citations = [
            {
                "index": idx,
                "chunk_id": item["chunk_id"],
                "source_uri": item["source_uri"],
                "pages": item["pages"],
            }
            for idx, item in enumerate(evidence, start=1)
        ]
        branch = self._branch_name(followups, followup_status, agent_enabled=self.agent_enabled)
        note("returned_chunks", len(citations))
        note("llm_calls", llm_calls)
        note(
            "context_chars",
            sum(len(str(item.get("text", ""))) for item in context.prompt_items),
        )
        response_payload: dict[str, Any] = {
            "question_id": question.question_id,
            "answer": answer.answer,
            "citations": citations,
            "used_retrieval": bool(citations),
            "followup": followup,
            "followup_status": followup_status,
            "followups": followups,
            "llm_calls": llm_calls,
            "agentic_branch": branch,
            "evidence": evidence,
            "context": [self._source(passage) for passage in context.passages.values()],
        }
        if multiple:
            response_payload["selected_options"] = answer.selected_options
        elif resolved_options is not None:
            response_payload["selected_option"] = selected_option
        return response_payload

    @staticmethod
    def _needs_evidence(
        answer: FinalAnswer, options: dict[str, str] | None, multiple: bool
    ) -> bool:
        if answer.answer.strip() == NO_INFORMATION:
            return True
        if multiple:
            return not answer.selected_options
        if options is not None:
            selected = extract_selected_option(answer.selected_option, answer.answer, options)
            return selected is None or (
                not answer.evidence_ids and is_unanswerable_option(options[selected])
            )
        return not answer.evidence_ids

    @staticmethod
    def _branch_name(
        followups: Sequence[dict[str, Any]],
        followup_status: str | None,
        *,
        agent_enabled: bool,
    ) -> str:
        if not agent_enabled:
            return "single_pass"
        if followups:
            return "+".join(str(item.get("action", "unknown")) for item in followups)
        if followup_status == "invalid_decision":
            return "fallback"
        return "direct_answer"

    async def _complete_final(
        self,
        question_text: str,
        context: Context,
        *,
        calculations: Sequence[dict[str, Any]] | None = None,
        options: dict[str, str] | None = None,
        multiple: bool = False,
        capture: ChatRunCapture | None = None,
        allow_calculation_only: bool = False,
        explain: bool = False,
        use_fallback: bool = False,
    ) -> tuple[FinalAnswer, int]:
        messages = build_final_messages(
            question_text,
            context,
            calculations=calculations,
            options=options,
            multiple=multiple,
            explain=explain,
        )
        if allow_calculation_only and calculations:
            messages[0]["content"] += (
                "\nNếu dữ kiện trong question và phép tính đã đủ, dùng kết quả trong calculations để trả lời. "
                "Chấp nhận evidence_ids rỗng khi chỉ cần dữ kiện đã cho trong đề."
            )
        max_attempts = 1 + self.final_answer_retries
        last_error: Exception | None = None
        fallback_active = use_fallback and self.fallback_complete is not None
        for attempt in range(1, max_attempts + 1):
            if capture is not None:
                capture.generation_called = True
                capture.messages = [dict(item) for item in messages]
            completer = self.fallback_complete if fallback_active and self.fallback_complete is not None else self.complete
            with stage("llm"):
                try:
                    raw = await completer(messages)
                except ChatOutputLimitError:
                    if not fallback_active and self.fallback_complete is not None:
                        fallback_active = True
                        raw = await self.fallback_complete(messages)
                    else:
                        raise
            try:
                return (
                    self._validate_answer(
                        FinalAnswer.model_validate_json(raw), context, options if multiple else None
                    ),
                    attempt,
                )
            except (ValidationError, ValueError) as exc:
                last_error = exc
                if attempt == max_attempts:
                    raise ValueError("Agentic RAG returned an invalid final answer") from exc
                allowed_ids = list(context.passages.keys())
                fields = '"selected_options":[...],' if multiple else ""
                messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            f"Đầu ra trước bị lỗi ({exc}). Hãy trả về DUY NHẤT JSON hợp lệ "
                            f'dạng {{"answer":"...",{fields}"evidence_ids":[...]}} với evidence_ids chỉ chọn từ {allowed_ids}.'
                        ),
                    },
                ]
        raise ValueError("Agentic RAG returned an invalid final answer") from last_error

    @staticmethod
    def _ordered_cluster(
        anchor: RetrievedPassage, extra: Sequence[RetrievedPassage]
    ) -> list[RetrievedPassage]:
        if isinstance(anchor.ordinal, int) and all(isinstance(p.ordinal, int) for p in extra):
            return sorted([anchor, *extra], key=lambda p: p.ordinal)
        return [anchor, *extra]

    @staticmethod
    def _validate_answer(
        answer: FinalAnswer, context: Context, multiple_options: dict[str, str] | None = None
    ) -> FinalAnswer:
        if any(key not in context.passages for key in answer.evidence_ids):
            raise ValueError("evidence ID was not supplied to the model")
        updates: dict[str, Any] = {"evidence_ids": list(dict.fromkeys(answer.evidence_ids))}
        if multiple_options is not None:
            if answer.selected_options is None:
                raise ValueError("Multiple-choice answer requires selected_options")
            choices = {normalize_choice_letter(choice) for choice in answer.selected_options}
            if not choices <= multiple_options.keys():
                raise ValueError("selected_options contains a letter outside the supplied options")
            updates["selected_options"] = sorted(choices)
        return answer.model_copy(update=updates)

    @staticmethod
    def _source(passage: RetrievedPassage) -> dict[str, Any]:
        pages = passage.metadata.get("pages") or []
        pdf_page = passage.metadata.get("pdf_page")
        if pdf_page is None and pages:
            pdf_page = pages[0]
        return {
            "chunk_id": passage.chunk_id,
            "source_uri": passage.source_uri,
            "heading_path": passage.heading_path,
            "pages": pages,
            "pdf_page": pdf_page,
        }


class AgenticChatService:
    """Drop-in replacement for single-pass ChatService used by /v1/chat, /v1/chat/agentic and Benchmark."""

    def __init__(
        self,
        *,
        retriever,
        expand: Expand,
        complete: Complete,
        complete_thinking: Complete | None = None,
        context_chars: int = 24000,
        max_steps: int = 2,
        agent_enabled: bool = True,
        final_answer_retries: int = 1,
    ):
        self.retriever = retriever
        self.expand = expand
        self.complete = complete
        self.complete_thinking = complete_thinking
        self.context_chars = context_chars
        self.max_steps = max_steps
        self.agent_enabled = agent_enabled
        self.final_answer_retries = final_answer_retries

    async def answer(
        self,
        *,
        message: str,
        top_k: int = 7,
        top_n: int = 30,
        mode: str = "hybrid",
        capture: ChatRunCapture | None = None,
        question_id: str | None = None,
        options: dict[str, str] | None = None,
        answer_mode: AnswerMode = "single",
        thinking: bool = False,
        search_query: str | None = None,
        initial_expression: str | None = None,
        explain: bool = False,
        include_reason: bool = False,
    ) -> dict[str, Any]:
        resolved_top_n = max(top_n, top_k * 3) if top_n == 30 else max(top_n, top_k)
        initial_retrieval_done = initial_expression is not None

        async def search(query: str) -> list[RetrievedPassage]:
            nonlocal initial_retrieval_done
            k = min(top_k + 1, 50) if initial_retrieval_done else top_k
            options: dict[str, Any] = {"top_n": max(resolved_top_n, k), "mode": mode}
            result = list(await self.retriever.retrieve(message=query, top_k=k, **options))
            initial_retrieval_done = True
            return result

        async def wider_search(query: str) -> list[RetrievedPassage]:
            wider_k = min(top_k + 1, 50)
            return list(await self.retriever.retrieve(
                message=query, top_k=wider_k, top_n=max(resolved_top_n, wider_k), mode=mode,
            ))

        agent = AgenticRAG(
            search=search,
            expand=self.expand,
            complete=self.complete_thinking if thinking and self.complete_thinking else self.complete,
            fallback_complete=self.complete if thinking and self.complete_thinking else None,
            wider_search=wider_search,
            context_chars=self.context_chars,
            agent_enabled=self.agent_enabled,
            max_steps=self.max_steps,
            final_answer_retries=self.final_answer_retries,
        )
        try:
            return await agent.answer(
                Question(
                    question=message,
                    question_id=question_id,
                    top_k=top_k,
                    options=options,
                    answer_mode=answer_mode,
                    explain=explain,
                ),
                capture=capture,
                search_query=search_query,
                initial_expression=initial_expression,
                include_reason=include_reason,
            )
        except (httpx.HTTPError, ResponseHandlingException, UnexpectedResponse, RuntimeError) as exc:
            if not initial_retrieval_done:
                if capture is not None:
                    capture.retrieval_error = type(exc).__name__
                return {
                    "question_id": question_id,
                    "answer": RETRIEVAL_UNAVAILABLE,
                    "citations": [],
                    "used_retrieval": False,
                    "fallback_reason": "retrieval_unavailable",
                    "followup": None,
                    "followup_status": None,
                    "followups": [],
                    "llm_calls": 0,
                    "agentic_branch": "retrieval_unavailable",
                    "evidence": [],
                    "context": [],
                }
            raise
