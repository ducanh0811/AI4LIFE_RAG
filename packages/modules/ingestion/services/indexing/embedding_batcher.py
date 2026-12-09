"""Bound final indexing embedding requests without changing encoder contracts."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter, sleep as _default_sleep

import httpx

from packages.logging import get_logger
from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.services.chunking.token_counter import TokenCounter
from packages.modules.ingestion.services.encoding import DenseEncoder

logger = get_logger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({408, 429})
_MAX_RETRY_BACKOFF_SECONDS = 10.0


def _is_transient_embedding_error(exc: Exception) -> bool:
    """Retry only transient network/upstream faults, never deterministic validation errors."""
    if isinstance(exc, (httpx.RequestError, ConnectionError, TimeoutError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status in _RETRYABLE_STATUS_CODES or status >= 500
    return False


@dataclass(frozen=True)
class _EmbeddingBatch:
    texts: tuple[str, ...]
    token_count: int


class EmbeddingBatchValidationError(ValueError):
    """A deterministic indexing-embedding input or response validation error."""

    error_code = "embedding_batch_validation_error"


class EmbeddingInputEmptyError(EmbeddingBatchValidationError):
    """Raised before HTTP when an indexing search text is empty."""

    error_code = "embedding_input_empty"


class EmbeddingInputTooLargeError(EmbeddingBatchValidationError):
    """Raised before HTTP when one search text exceeds the hard input limit."""

    error_code = "embedding_input_too_large"


class EmbeddingResponseCardinalityError(EmbeddingBatchValidationError):
    """Raised when an encoder response cannot map one vector to each input."""

    error_code = "embedding_response_cardinality_mismatch"


class IndexingEmbeddingBatcher:
    """Encode ordered indexing texts in sequential, token-bounded requests."""

    def __init__(
        self,
        *,
        token_counter: TokenCounter,
        batch_size: int,
        max_payload_tokens: int,
        max_input_tokens: int,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.0,
        sleep: Callable[[float], None] = _default_sleep,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if max_payload_tokens < 1:
            raise ValueError("max_payload_tokens must be positive")
        if max_input_tokens < 1:
            raise ValueError("max_input_tokens must be positive")
        if max_input_tokens > max_payload_tokens:
            raise ValueError("max_input_tokens must not exceed max_payload_tokens")
        if max_retries < 0:
            raise ValueError("max_retries must not be negative")
        if retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must not be negative")
        self._token_counter = token_counter
        self._batch_size = batch_size
        self._max_payload_tokens = max_payload_tokens
        self._max_input_tokens = max_input_tokens
        self._max_retries = max_retries
        self._retry_backoff_seconds = retry_backoff_seconds
        self._sleep = sleep

    @classmethod
    def from_settings(
        cls, *, token_counter: TokenCounter, settings: Settings
    ) -> IndexingEmbeddingBatcher:
        return cls(
            token_counter=token_counter,
            batch_size=settings.indexing_embedding_batch_size,
            max_payload_tokens=settings.indexing_embedding_max_payload_tokens,
            max_input_tokens=settings.indexing_embedding_max_input_tokens,
            max_retries=settings.indexing_embedding_max_retries,
            retry_backoff_seconds=settings.indexing_embedding_retry_backoff_seconds,
        )

    def encode_many(
        self,
        *,
        texts: Sequence[str],
        dense_encoder: DenseEncoder,
    ) -> tuple[tuple[float, ...], ...]:
        """Return vectors in the input order, issuing no request for empty input."""
        started_at = perf_counter()
        try:
            batches = self._batches(texts)
        except Exception as exc:
            self._log_failure(
                error=exc,
                input_count=len(texts),
                elapsed_ms=self._elapsed_ms(started_at),
                failure_phase="validation",
            )
            raise

        vectors: list[tuple[float, ...]] = []
        total_tokens = sum(batch.token_count for batch in batches)
        retry_count = 0
        failure_batch_index: int | None = None
        failure_batch: _EmbeddingBatch | None = None
        try:
            for batch_index, batch in enumerate(batches):
                failure_batch_index = batch_index
                failure_batch = batch
                batch_vectors, batch_retries = self._encode_batch_with_retry(
                    batch=batch,
                    batch_index=batch_index,
                    batch_count=len(batches),
                    dense_encoder=dense_encoder,
                )
                retry_count += batch_retries
                vectors.extend(batch_vectors)
        except Exception as exc:
            self._log_failure(
                error=exc,
                batch_count=len(batches),
                failure_batch_index=failure_batch_index,
                failure_batch_inputs=len(failure_batch.texts) if failure_batch else 0,
                failure_batch_tokens=failure_batch.token_count if failure_batch else 0,
                input_count=len(texts),
                total_tokens=total_tokens,
                retry_count=retry_count,
                elapsed_ms=self._elapsed_ms(started_at),
                failure_phase="encoding",
            )
            raise
        logger.info(
            "indexing.embedding.completed",
            batch_count=len(batches),
            input_count=len(texts),
            total_tokens=total_tokens,
            max_batch_inputs=max((len(batch.texts) for batch in batches), default=0),
            max_batch_tokens=max((batch.token_count for batch in batches), default=0),
            retry_count=retry_count,
            vector_count=len(vectors),
            elapsed_ms=self._elapsed_ms(started_at),
        )
        return tuple(vectors)

    def _encode_batch_with_retry(
        self,
        *,
        batch: _EmbeddingBatch,
        batch_index: int,
        batch_count: int,
        dense_encoder: DenseEncoder,
    ) -> tuple[tuple[tuple[float, ...], ...], int]:
        max_attempts = self._max_retries + 1
        retries_used = 0
        for attempt in range(1, max_attempts + 1):
            try:
                batch_vectors = dense_encoder.encode_many(batch.texts)
                if len(batch_vectors) != len(batch.texts):
                    raise EmbeddingResponseCardinalityError(
                        "embedding encoder must return one vector per batch input"
                    )
                return batch_vectors, retries_used
            except Exception as exc:
                if not _is_transient_embedding_error(exc) or attempt == max_attempts:
                    raise
                retries_used += 1
                delay = min(
                    self._retry_backoff_seconds * (2 ** (attempt - 1)),
                    _MAX_RETRY_BACKOFF_SECONDS,
                )
                status_code = (
                    exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                )
                logger.warning(
                    "indexing.embedding.batch_retrying",
                    batch_index=batch_index,
                    batch_count=batch_count,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    delay_seconds=delay,
                    error_type=type(exc).__name__,
                    status_code=status_code,
                )
                if delay > 0:
                    self._sleep(delay)
        raise AssertionError("unreachable embedding batch retry state")

    def _batches(self, texts: Sequence[str]) -> tuple[_EmbeddingBatch, ...]:
        batches: list[_EmbeddingBatch] = []
        current: list[str] = []
        current_tokens = 0

        for index, text in enumerate(texts):
            token_count = self._validate_input(text=text, index=index)
            if current and (
                len(current) >= self._batch_size
                or current_tokens + token_count > self._max_payload_tokens
            ):
                batches.append(_EmbeddingBatch(texts=tuple(current), token_count=current_tokens))
                current = []
                current_tokens = 0
            current.append(text)
            current_tokens += token_count

        if current:
            batches.append(_EmbeddingBatch(texts=tuple(current), token_count=current_tokens))
        return tuple(batches)

    @staticmethod
    def _elapsed_ms(started_at: float) -> int:
        return round((perf_counter() - started_at) * 1000)

    @staticmethod
    def _log_failure(error: Exception, **metrics: object) -> None:
        logger.warning(
            "indexing.embedding.failed",
            error_type=type(error).__name__,
            **metrics,
        )

    def _validate_input(self, *, text: str, index: int) -> int:
        if not isinstance(text, str):
            raise TypeError("texts must contain only strings")
        if not text.strip():
            raise EmbeddingInputEmptyError(f"embedding input at index {index} must not be empty")
        token_count = self._token_counter.count(text)
        if token_count < 1:
            raise EmbeddingInputEmptyError(
                f"embedding input at index {index} has no countable tokens"
            )
        if token_count > self._max_input_tokens:
            raise EmbeddingInputTooLargeError(
                f"embedding input at index {index} has {token_count} tokens; "
                f"maximum is {self._max_input_tokens}"
            )
        return token_count
