"""Request and structured LLM output schemas for Agentic RAG."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .ocr import ImageDataUrl

AnswerMode = Literal["single", "multiple"]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(default="", max_length=16000)
    image: ImageDataUrl | None = None
    top_k: int = Field(default=8, ge=1, le=50)
    options: dict[str, str] | None = None
    answer_mode: AnswerMode = "single"
    thinking: bool = False
    explain: bool = False

    @model_validator(mode="after")
    def has_question(self):
        if not self.message.strip() and self.image is None:
            raise ValueError("message cannot be blank without an image")
        return self


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=16000)
    question_id: str | None = None
    top_k: int = Field(default=8, ge=1, le=50)
    options: dict[str, str] | None = None
    answer_mode: AnswerMode = "single"
    thinking: bool = False
    explain: bool = False
    image: str | None = None


class FinalAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    answer: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)
    selected_option: str | None = None
    selected_options: list[str] | None = None


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    reason: str | None = None
    action: Literal["answer", "search_again", "expand", "calculate"]
    answer: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    selected_option: str | None = None
    selected_options: list[str] | None = None
    query: str | None = None
    chunk_id: str | None = None
    expression: str | None = None
