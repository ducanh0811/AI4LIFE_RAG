import pytest

from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.services.chunking.token_counter import RegexTokenCounter
from packages.modules.ingestion.services.indexing.embedding_batcher import (
    EmbeddingInputEmptyError,
    EmbeddingInputTooLargeError,
    EmbeddingResponseCardinalityError,
    IndexingEmbeddingBatcher,
)


class WordCounter:
    """One token per whitespace-separated word keeps batch maths obvious."""

    def count(self, text: str) -> int:
        return len(text.split())


class RecordingEncoder:
    def __init__(self, dimension: int = 2) -> None:
        self.batches: list[tuple[str, ...]] = []
        self._dimension = dimension

    def encode_many(self, texts):
        self.batches.append(tuple(texts))
        return tuple((0.5,) * self._dimension for _ in texts)


def _batcher(
    *, batch_size: int = 10, max_payload_tokens: int = 4000, max_input_tokens: int = 1200
) -> IndexingEmbeddingBatcher:
    return IndexingEmbeddingBatcher(
        token_counter=WordCounter(),
        batch_size=batch_size,
        max_payload_tokens=max_payload_tokens,
        max_input_tokens=max_input_tokens,
    )


def test_vectors_are_returned_in_input_order_across_batches():
    encoder = RecordingEncoder()
    texts = ["one", "two", "three", "four", "five"]

    vectors = _batcher(batch_size=2).encode_many(texts=texts, dense_encoder=encoder)

    assert len(vectors) == 5
    assert encoder.batches == [("one", "two"), ("three", "four"), ("five",)]


def test_batch_size_bounds_the_number_of_inputs_per_request():
    encoder = RecordingEncoder()

    _batcher(batch_size=3).encode_many(texts=["a", "b", "c", "d"], dense_encoder=encoder)

    assert [len(batch) for batch in encoder.batches] == [3, 1]


def test_payload_token_budget_closes_a_batch_before_the_size_limit():
    encoder = RecordingEncoder()
    # Three tokens each, with a six-token payload ceiling: two inputs per request.
    texts = ["a b c", "d e f", "g h i"]

    _batcher(batch_size=10, max_payload_tokens=6, max_input_tokens=6).encode_many(
        texts=texts, dense_encoder=encoder
    )

    assert encoder.batches == [("a b c", "d e f"), ("g h i",)]


def test_empty_input_sequence_issues_no_request():
    encoder = RecordingEncoder()

    assert _batcher().encode_many(texts=[], dense_encoder=encoder) == ()
    assert encoder.batches == []


def test_blank_text_is_rejected_before_any_request_is_issued():
    encoder = RecordingEncoder()

    with pytest.raises(EmbeddingInputEmptyError) as info:
        _batcher().encode_many(texts=["fine", "   "], dense_encoder=encoder)

    assert "index 1" in str(info.value)
    assert encoder.batches == []


def test_oversized_single_input_is_rejected_before_any_request_is_issued():
    encoder = RecordingEncoder()

    with pytest.raises(EmbeddingInputTooLargeError) as info:
        _batcher(max_input_tokens=2, max_payload_tokens=10).encode_many(
            texts=["one two three"], dense_encoder=encoder
        )

    assert "maximum is 2" in str(info.value)
    assert encoder.batches == []


def test_encoder_returning_the_wrong_vector_count_is_reported_as_a_cardinality_error():
    class ShortEncoder:
        def encode_many(self, texts):
            return ((0.5,),)

    with pytest.raises(EmbeddingResponseCardinalityError):
        _batcher(batch_size=2).encode_many(texts=["a", "b"], dense_encoder=ShortEncoder())


def test_validation_errors_are_permanent_because_they_subclass_value_error():
    for error in (
        EmbeddingInputEmptyError,
        EmbeddingInputTooLargeError,
        EmbeddingResponseCardinalityError,
    ):
        assert issubclass(error, ValueError)


def test_typed_errors_expose_stable_codes_for_the_failure_callback():
    assert EmbeddingInputEmptyError.error_code == "embedding_input_empty"
    assert EmbeddingInputTooLargeError.error_code == "embedding_input_too_large"
    assert EmbeddingResponseCardinalityError.error_code == "embedding_response_cardinality_mismatch"


def test_constructor_rejects_impossible_limits():
    with pytest.raises(ValueError):
        _batcher(batch_size=0)
    with pytest.raises(ValueError):
        _batcher(max_payload_tokens=0)
    with pytest.raises(ValueError):
        _batcher(max_input_tokens=0)
    with pytest.raises(ValueError) as info:
        _batcher(max_input_tokens=100, max_payload_tokens=10)
    assert "must not exceed max_payload_tokens" in str(info.value)


def test_from_settings_reads_the_indexing_embedding_limits():
    settings = Settings(
        indexing_embedding_batch_size=4,
        indexing_embedding_max_payload_tokens=900,
        indexing_embedding_max_input_tokens=300,
    )
    encoder = RecordingEncoder()

    batcher = IndexingEmbeddingBatcher.from_settings(
        token_counter=RegexTokenCounter(), settings=settings
    )
    batcher.encode_many(texts=["a", "b", "c", "d", "e"], dense_encoder=encoder)

    assert [len(batch) for batch in encoder.batches] == [4, 1]
