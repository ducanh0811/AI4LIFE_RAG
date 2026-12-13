"""HTTP entry points for Agentic RAG (/v1/chat, /v1/chat/agentic, /v1/agentic/chat)."""

import httpx
from fastapi import APIRouter, HTTPException, Request
from qdrant_client.http.exceptions import ApiException

from packages.observability import stage

from .mcq import normalize_options, resolve_mcq_input
from .ocr import OcrDraft, ocr_messages
from .schemas import AnswerMode, ChatRequest, Question

router = APIRouter(tags=["chat", "agentic-rag"])


async def _read_image(request: Request, image: str) -> OcrDraft:
    """Transcribe the image: retrieval is text-only, the answering model also gets the image."""
    try:
        with stage("ocr"):
            raw = await request.app.state.complete_ocr(ocr_messages(image))
        return OcrDraft.model_validate_json(raw)
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Model đọc ảnh phản hồi quá lâu.") from exc
    except (httpx.HTTPError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Không đọc được ảnh câu hỏi từ model.") from exc


async def _run_chat(
    request: Request,
    *,
    message: str,
    top_k: int,
    question_id: str | None = None,
    options: dict[str, str] | None = None,
    answer_mode: AnswerMode = "single",
    thinking: bool = False,
    explain: bool = False,
    image: str | None = None,
):
    state = request.app.state
    draft = None
    image_args = {}
    with state.telemetry.trace("chat") as trace:
        if image is not None:
            draft = await _read_image(request, image)
            # Typed text goes after the transcription so inline A–D options still parse.
            message = f"{draft.question}\n{message.strip()}".strip()[:16000]
            options = normalize_options(options) or normalize_options(draft.options)
            if draft.answer_mode == "multiple" and resolve_mcq_input(message, options)[1]:
                answer_mode = "multiple"
            image_args = {"image": image}
        if answer_mode == "multiple" and not resolve_mcq_input(message, options)[1]:
            raise HTTPException(status_code=422, detail="Câu chọn nhiều cần ít nhất hai phương án.")
        try:
            with stage("answering"):
                result = await state.chat.answer(
                    message=message,
                    top_k=top_k,
                    top_n=max(30, top_k * 3),
                    question_id=question_id,
                    options=options,
                    answer_mode=answer_mode,
                    thinking=thinking,
                    explain=explain,
                    **image_args,
                )
        except ValueError as exc:
            raise HTTPException(
                status_code=502,
                detail="Agentic RAG returned an invalid answer",
            ) from exc
        except ApiException as exc:
            raise HTTPException(status_code=502, detail="Qdrant retrieval unavailable") from exc
    if draft is not None:
        result = {
            **result,
            "llm_calls": result.get("llm_calls", 0) + 1,
            "image_draft": draft.model_dump(),
        }
    return {**result, "performance": trace.export()}


@router.post("/chat")
async def chat(body: ChatRequest, request: Request):
    return await _run_chat(
        request, message=body.message, top_k=body.top_k, options=body.options,
        answer_mode=body.answer_mode, thinking=body.thinking, explain=body.explain, image=body.image,
    )


@router.post("/chat/agentic")
async def agentic_chat(body: ChatRequest, request: Request):
    return await _run_chat(
        request, message=body.message, top_k=body.top_k, options=body.options,
        answer_mode=body.answer_mode, thinking=body.thinking, explain=body.explain, image=body.image,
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
        explain=body.explain,
    )
