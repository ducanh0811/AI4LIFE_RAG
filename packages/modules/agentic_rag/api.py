"""HTTP entry points for Agentic RAG (/v1/chat, /v1/chat/agentic, /v1/agentic/chat)."""

from time import perf_counter

import httpx
from fastapi import APIRouter, HTTPException, Request
from qdrant_client.http.exceptions import ApiException

from .mcq import resolve_mcq_input
from .ocr import OcrDraft, OcrRequest, ocr_messages
from .schemas import AnswerMode, ChatRequest, Question

router = APIRouter(tags=["chat", "agentic-rag"])


@router.post("/chat/ocr")
async def read_question_image(body: OcrRequest, request: Request):
    started = perf_counter()
    try:
        raw = await request.app.state.complete_ocr(ocr_messages(body.image))
        draft = OcrDraft.model_validate_json(raw)
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Model đọc ảnh phản hồi quá lâu.") from exc
    except (httpx.HTTPError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Không đọc được ảnh câu hỏi từ model.") from exc
    return {**draft.model_dump(), "elapsed_ms": round((perf_counter() - started) * 1000, 1)}

async def _run_chat(
    request: Request,
    *,
    message: str,
    top_k: int,
    question_id: str | None = None,
    options: dict[str, str] | None = None,
    answer_mode: AnswerMode = "single",
    thinking: bool = False,
):
    if answer_mode == "multiple" and not resolve_mcq_input(message, options)[1]:
        raise HTTPException(status_code=422, detail="Câu chọn nhiều cần ít nhất hai phương án.")
    state = request.app.state
    try:
        with state.telemetry.trace("chat") as trace:
            result = await state.chat.answer(
                message=message,
                top_k=top_k,
                top_n=max(30, top_k * 3),
                question_id=question_id,
                options=options,
                answer_mode=answer_mode,
                thinking=thinking,
            )
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail="Agentic RAG returned an invalid answer",
        ) from exc
    except ApiException as exc:
        raise HTTPException(status_code=502, detail="Qdrant retrieval unavailable") from exc
    return {**result, "performance": trace.export()}


@router.post("/chat")
async def chat(body: ChatRequest, request: Request):
    return await _run_chat(
        request, message=body.message, top_k=body.top_k, options=body.options,
        answer_mode=body.answer_mode, thinking=body.thinking,
    )


@router.post("/chat/agentic")
async def agentic_chat(body: ChatRequest, request: Request):
    return await _run_chat(
        request, message=body.message, top_k=body.top_k, options=body.options,
        answer_mode=body.answer_mode, thinking=body.thinking,
    )


@router.post("/agentic/chat")
async def agentic_question(body: Question, request: Request):
    return await _run_chat(
        request,
        message=body.question,
        top_k=body.top_k,
        question_id=body.question_id,
        options=body.options,
        answer_mode=body.answer_mode,
        thinking=body.thinking,
    )
