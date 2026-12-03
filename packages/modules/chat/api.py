from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=16000)
    top_k: int = Field(default=8, ge=1, le=50)
    kb_id: list[str] | None = Field(default=None, min_length=1, max_length=32)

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
            kb_ids=body.kb_id,
        )
    return {**result, "performance": trace.export()}
