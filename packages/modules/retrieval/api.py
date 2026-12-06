from dataclasses import asdict
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

router = APIRouter(tags=["retrieval"])


class ExpandRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str = Field(min_length=1, max_length=128)
    limit: int = Field(default=1, ge=1, le=10)


@router.post("/retrieve/expand")
async def expand(body: ExpandRequest, request: Request):
    with request.app.state.telemetry.trace("retrieval") as trace:
        result = await request.app.state.expansion.expand(chunk_id=body.chunk_id, limit=body.limit)
    return {**result, "performance": trace.export()}


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=16000)
    top_k: int = Field(default=8, ge=1, le=50)
    top_n: int = Field(default=50, ge=1, le=500)
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"

    @field_validator("message")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("message cannot be blank")
        return value

    @model_validator(mode="after")
    def candidate_limit(self):
        if self.top_n < self.top_k:
            raise ValueError("top_n must be >= top_k")
        return self


@router.post("/retrieve")
async def retrieve(body: RetrieveRequest, request: Request):
    with request.app.state.telemetry.trace("retrieval") as trace:
        passages = await request.app.state.retriever.retrieve(
            message=body.message,
            top_k=body.top_k,
            top_n=body.top_n,
            mode=body.mode,
        )
    return {
        "query": body.message,
        "results": [asdict(p) for p in passages],
        "performance": trace.export(),
    }
