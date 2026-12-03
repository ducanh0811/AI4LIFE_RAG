"""Token counters used by Markdown chunking decisions."""

from __future__ import annotations

import re
from typing import Protocol, runtime_checkable

from packages.modules.ingestion.core.config import Settings


@runtime_checkable
class TokenCounter(Protocol):
    """Count tokens for routing limits without binding the router to a model."""

    def count(self, text: str) -> int:
        """Return a deterministic token count or estimate for *text*."""


class RegexTokenCounter:
    """A deterministic, model-agnostic estimate until a model tokenizer is supplied.

    It counts word-like runs and standalone punctuation.  This is intentionally
    named an estimate: it must not be presented as the Qwen embedding model's
    tokenizer output.
    """

    _TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def count(self, text: str) -> int:
        return len(self._TOKEN.findall(text))


class QwenTokenizerCounter:
    """Count text with the tokenizer paired with the configured Qwen model.

    Only tokenizer assets are loaded; model weights are never loaded.  The
    loader is lazy so API processes that do not yet route chunks do not pay the
    startup cost.  ``local_files_only`` is normally true in production: the
    Docker image pre-caches the declared tokenizer during build, making a
    missing cache a visible deployment error instead of a hidden network call.
    """

    def __init__(self, *, model_name: str, local_files_only: bool = True) -> None:
        if not model_name.strip():
            raise ValueError("model_name must not be empty")
        self._model_name = model_name
        self._local_files_only = local_files_only
        self._tokenizer: object | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> QwenTokenizerCounter:
        return cls(
            model_name=settings.tokenizer_model,
            local_files_only=settings.tokenizer_local_files_only,
        )

    def count(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        tokenizer = self._get_tokenizer()
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        return len(token_ids)

    def _get_tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self._model_name,
                local_files_only=self._local_files_only,
                use_fast=True,
            )
        return self._tokenizer
