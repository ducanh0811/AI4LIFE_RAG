from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from packages.modules.chat.agentic import AgenticRAGPipeline

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=16000)
    top_k: int = Field(default=8, ge=1, le=50)

    @field_validator("message")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("message cannot be blank")
        return value


@router.post("/chat")
async def chat(body: ChatRequest, request: Request):
    with request.app.state.telemetry.trace("chat") as trace:
        result = await request.app.state.chat.answer(
            message=body.message,
            top_k=body.top_k,
        )
    return {**result, "performance": trace.export()}


@router.post("/chat/agentic", responses={501: {"description": "Agentic RAG placeholder"}})
async def agentic_chat(body: ChatRequest):
    try:
        return await AgenticRAGPipeline().answer(message=body.message, top_k=body.top_k)
    except NotImplementedError as exc:
        raise HTTPException(
            status_code=501,
            detail={"code": "agentic_rag_not_implemented", "message": str(exc)},
        ) from exc
