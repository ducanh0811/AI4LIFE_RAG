import pytest
from pydantic import ValidationError

from packages.modules.ingestion.core.config import Settings


def test_defaults_describe_a_locally_runnable_service():
    settings = Settings()

    assert settings.qdrant_collection_name == "document_chunks"
    assert settings.neo4j_database == "neo4j"
    assert settings.tokenizer_model == "microsoft/harrier-oss-v1-0.6b"
    assert settings.embedding_model == settings.tokenizer_model


def test_neo4j_uri_is_composed_from_host_and_bolt_port():
    settings = Settings(neo4j_host="neo4j", neo4j_bolt_port=7687)

    assert settings.neo4j_uri == "bolt://neo4j:7687"


def test_a_blank_qdrant_api_key_becomes_none_so_the_client_stays_on_http():
    # qdrant-client switches to HTTPS when an api key is present, and an empty
    # string from a Kubernetes secret would silently break a plain-HTTP Qdrant.
    for blank in ("", "   ", "\n"):
        assert Settings(qdrant_api_key=blank).qdrant_api_key is None

    assert Settings(qdrant_api_key="real-key").qdrant_api_key == "real-key"


def test_the_operation_store_falls_back_to_the_celery_broker():
    fallback = Settings(operation_store_redis_url=None, celery_broker_url="redis://broker:6379/2")
    explicit = Settings(
        operation_store_redis_url="redis://store:6379/5", celery_broker_url="redis://broker:6379/2"
    )

    assert fallback.resolved_operation_store_redis_url == "redis://broker:6379/2"
    assert explicit.resolved_operation_store_redis_url == "redis://store:6379/5"


def test_normalized_documents_use_a_configurable_local_directory(tmp_path):
    assert Settings(data_dir=tmp_path).data_dir == tmp_path


def test_chunk_token_limits_must_be_ordered():
    with pytest.raises(ValidationError) as info:
        Settings(chunk_target_tokens=800, chunk_soft_max_tokens=700, chunk_hard_max_tokens=900)

    assert "target <= soft maximum <= hard maximum" in str(info.value)


def test_the_minimum_chunk_size_cannot_exceed_the_target():
    with pytest.raises(ValidationError) as info:
        Settings(chunk_min_tokens=600, chunk_target_tokens=500)

    assert "CHUNK_MIN_TOKENS" in str(info.value)


def test_a_zero_minimum_chunk_size_is_rejected():
    with pytest.raises(ValidationError):
        Settings(chunk_min_tokens=0)


def test_the_semantic_threshold_cannot_be_below_the_target_chunk_size():
    with pytest.raises(ValidationError) as info:
        Settings(chunk_target_tokens=500, chunk_semantic_min_tokens=400)

    assert "CHUNK_SEMANTIC_MIN_TOKENS" in str(info.value)


def test_the_semantic_distance_percentile_must_be_a_percentile():
    for value in (0, -1, 100.1):
        with pytest.raises(ValidationError) as info:
            Settings(chunk_semantic_distance_percentile=value)
        assert "PERCENTILE must be in (0, 100]" in str(info.value)

    # 100 is inclusive.
    settings = Settings(chunk_semantic_distance_percentile=100)
    assert settings.chunk_semantic_distance_percentile == 100


def test_the_tiny_chunk_ratio_must_be_a_ratio():
    for value in (-0.1, 1.1):
        with pytest.raises(ValidationError) as info:
            Settings(chunk_max_tiny_ratio=value)
        assert "CHUNK_MAX_TINY_RATIO" in str(info.value)


def test_a_negative_context_prefix_budget_is_rejected():
    with pytest.raises(ValidationError):
        Settings(chunk_context_prefix_max_tokens=-1)


def test_an_empty_tokenizer_model_is_rejected():
    with pytest.raises(ValidationError) as info:
        Settings(tokenizer_model="   ")

    assert "TOKENIZER_MODEL must not be empty" in str(info.value)


def test_a_single_embedding_input_cannot_exceed_the_whole_payload_budget():
    with pytest.raises(ValidationError) as info:
        Settings(
            indexing_embedding_max_input_tokens=5000,
            indexing_embedding_max_payload_tokens=4000,
        )

    assert "must not exceed" in str(info.value)


def test_embedding_batch_limits_must_be_positive():
    for kwargs in (
        {"indexing_embedding_batch_size": 0},
        {"indexing_embedding_max_payload_tokens": 0},
        {"indexing_embedding_max_input_tokens": 0},
        {"indexing_embedding_max_retries": -1},
        {"indexing_embedding_retry_backoff_seconds": -0.1},
    ):
        with pytest.raises(ValidationError):
            Settings(**kwargs)


def test_broker_and_checkpoint_lifetimes_must_be_usable():
    with pytest.raises(ValidationError):
        Settings(celery_redis_visibility_timeout_seconds=0)
    with pytest.raises(ValidationError):
        Settings(operation_checkpoint_ttl_seconds=0)
    with pytest.raises(ValidationError):
        Settings(operation_completed_ttl_seconds=-1)
