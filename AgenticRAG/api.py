"""HTTP entry point for the AI4Industry chat."""

import httpx
from fastapi import APIRouter, HTTPException, Request
from qdrant_client.http.exceptions import ApiException

from .adapters import ModelUnavailable
from .core import Question

router = APIRouter(tags=["agentic-rag"])


@router.post("/agentic/chat")
async def agentic_chat(body: Question, request: Request):
    try:
        with request.app.state.telemetry.trace("chat"):
            return await request.app.state.agentic_rag.answer(body)
    except ModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ApiException, httpx.HTTPError, RuntimeError, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail="Không thể lấy câu trả lời. Kiểm tra cấu hình Qdrant, Harrier và LLM.",
        ) from exc
