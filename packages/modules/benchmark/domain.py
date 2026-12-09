"""Validated dataset and run contracts; gold stays outside answer generation."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Evidence(StrictModel):
    page: int = Field(ge=1)
    quote: str | None = None
    figure_id: str | None = None
    note: str | None = None
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)

    @model_validator(mode="after")
    def meaningful_evidence(self):
        if not any(value and value.strip() for value in (self.quote, self.figure_id, self.note)):
            raise ValueError("evidence requires quote, figure_id or note")
        return self


class BenchmarkCase(StrictModel):
    id: str = Field(min_length=1, max_length=128)
    difficulty: str = Field(min_length=1, max_length=80)
    type: str = Field(min_length=1, max_length=80)
    needs_image: bool
    hops: int = Field(ge=1)
    question: str = Field(min_length=1, max_length=16000)
    answer: str = Field(min_length=1)
    key_facts: list[str]
    evidence: list[Evidence]
    pages: list[int]
    section: str

    @field_validator("id", "difficulty", "type", "question", "answer")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("pages")
    @classmethod
    def positive_pages(cls, values):
        if any(value < 1 for value in values):
            raise ValueError("pages must be positive integers")
        return values

    @field_validator("key_facts")
    @classmethod
    def nonblank_facts(cls, values):
        if any(not value.strip() for value in values):
            raise ValueError("key facts must not be blank")
        return values


class BenchmarkDataset(StrictModel):
    id: str
    name: str = Field(min_length=1, max_length=240)
    sha256: str
    cases: list[BenchmarkCase]


class CaseFilters(StrictModel):
    difficulty: list[str] = Field(default_factory=list)
    types: list[str] = Field(default_factory=list)
    needs_image: bool | None = None
    min_hops: int | None = Field(default=None, ge=1)
    max_hops: int | None = Field(default=None, ge=1)
    case_ids: list[str] = Field(default_factory=list)
    limit: int | None = Field(default=None, ge=1, le=1000)
    partition: Literal["full", "development", "holdout"] = "full"

    @model_validator(mode="after")
    def hops_order(self):
        if self.min_hops is not None and self.max_hops is not None and self.min_hops > self.max_hops:
            raise ValueError("min_hops must not exceed max_hops")
        return self


class RetrievalConfig(StrictModel):
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    top_k: int = Field(default=8, ge=1, le=50)
    top_n: int = Field(default=50, ge=1, le=500)

    @model_validator(mode="after")
    def candidate_limit(self):
        if self.top_n < self.top_k:
            raise ValueError("top_n must be >= top_k")
        return self


class BenchmarkRunConfig(StrictModel):
    dataset_id: str
    mode: Literal["retrieval", "qa"] = "retrieval"
    filters: CaseFilters = Field(default_factory=CaseFilters)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    judge_enabled: bool = False
    concurrency: int = Field(default=1, ge=1, le=4)
    parent_run_id: str | None = None
    expected_source_uri: str | None = None

    @model_validator(mode="after")
    def judge_requires_qa(self):
        if self.judge_enabled and self.mode != "qa":
            raise ValueError("Semantic judge is available only in QA mode")
        return self


class CaseResult(StrictModel):
    case_id: str
    state: Literal["pending", "running", "completed", "failed", "skipped"]
    question: str
    difficulty: str
    type: str
    needs_image: bool
    hops: int
    answer: str | None = None
    gold: dict[str, Any] = Field(default_factory=dict)
    passages: list[dict[str, Any]] = Field(default_factory=list)
    supplied_context: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    timings: dict[str, Any] = Field(default_factory=dict)
    usage: dict[str, int] | None = None
    agentic: dict[str, Any] = Field(default_factory=dict)
    grading: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
