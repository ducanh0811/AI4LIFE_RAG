"""Portable input for chunks prepared before ingestion."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PreparedChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)
    title: str = Field(min_length=1, max_length=240)
    summary: str = Field(min_length=1, max_length=1200)
    keywords: list[str] = Field(min_length=3, max_length=7)
    heading_path: list[str] = Field(default_factory=list)
    content_type: str = "prose"
    token_count: int = Field(default=0, ge=0)
    context_prefix: str | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("title", "summary")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("title and summary must not be blank")
        return value.strip()

    @field_validator("keywords")
    @classmethod
    def unique_keywords(cls, values):
        values = [value.strip() for value in values]
        if any(not value or len(value) > 160 for value in values):
            raise ValueError("keywords must be nonblank short terms")
        if len({value.casefold() for value in values}) != len(values):
            raise ValueError("keywords must be distinct")
        return values
