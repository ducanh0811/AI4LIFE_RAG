import hashlib

import pytest
from pydantic import ValidationError

from packages.modules.ingestion.api.schemas import IngestionBatchRequest, NormalizedDocumentRequest

TEXT = "# Catalog\n\nQuat ly tam CF-200 co luu luong 18.000 m3/h.\n"


def _normalized_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": "1.0",
        "ingestion_job_id": "ing-1",
        "tenant_id": "t_e2e",
        "document_id": "doc_e2e",
        "source": {
            "connector": "upload",
            "file_name": "catalog.md",
            "content_type": "text/markdown",
            "storage_uri": "local://novodan-platform/upload/catalog.md",
        },
        "metadata": {"kb_id": "kb_e2e"},
        "content": {"text": TEXT},
        "lang": "vi",
        "doc_type": "catalog thiáº¿t bá»‹",
        "extraction": {"extractor": "docling", "warnings": []},
        "normalized": {
            "text": TEXT,
            "content_hash": hashlib.sha256(TEXT.encode("utf-8")).hexdigest(),
            "normalization_version": "1.0",
        },
    }
    payload.update(overrides)
    return payload


def test_valid_normalized_document_is_accepted():
    document = NormalizedDocumentRequest.model_validate(_normalized_payload())

    assert document.document_id == "doc_e2e"
    assert document.filename == "catalog.md"
    assert document.language == "vi"
    assert document.doc_type == "catalog thiáº¿t bá»‹"


def test_content_hash_must_be_the_sha256_of_the_normalized_text():
    payload = _normalized_payload()
    payload["normalized"] = {**payload["normalized"], "content_hash": "0" * 64}

    with pytest.raises(ValidationError) as info:
        NormalizedDocumentRequest.model_validate(payload)

    assert "must be the SHA-256 of normalized.text" in str(info.value)


def test_sha256_uri_prefix_is_accepted_and_stripped():
    digest = hashlib.sha256(TEXT.encode("utf-8")).hexdigest()
    payload = _normalized_payload()
    payload["normalized"] = {**payload["normalized"], "content_hash": f"sha256:{digest}"}

    document = NormalizedDocumentRequest.model_validate(payload)

    assert document.normalized.content_hash == digest


def test_repository_fixture_placeholder_no_longer_bypasses_the_hash_check():
    payload = _normalized_payload()
    payload["normalized"] = {**payload["normalized"], "content_hash": "<sha256>"}

    with pytest.raises(ValidationError) as info:
        NormalizedDocumentRequest.model_validate(payload)

    assert "must be the SHA-256 of normalized.text" in str(info.value)


def test_blank_normalized_text_is_rejected():
    payload = _normalized_payload()
    payload["normalized"] = {
        "text": "   \n",
        "content_hash": "<sha256>",
        "normalization_version": "1.0",
    }

    with pytest.raises(ValidationError) as info:
        NormalizedDocumentRequest.model_validate(payload)

    assert "normalized.text cannot be blank" in str(info.value)


def test_unknown_top_level_fields_are_refused():
    with pytest.raises(ValidationError):
        NormalizedDocumentRequest.model_validate(_normalized_payload(unexpected="x"))


@pytest.mark.parametrize(
    "field,value",
    [("document_version_id", "v1"), ("file_version_id", "f1"), ("version_sequence", 1)],
)
def test_document_version_contract_is_refused(field, value):
    with pytest.raises(ValidationError):
        NormalizedDocumentRequest.model_validate(_normalized_payload(**{field: value}))


def test_filename_falls_back_to_the_document_id():
    payload = _normalized_payload()
    payload["source"] = {"connector": "upload"}

    document = NormalizedDocumentRequest.model_validate(payload)

    assert document.filename == "doc_e2e.normalized.json"


def test_event_metadata_keeps_the_correlation_fields():
    metadata = NormalizedDocumentRequest.model_validate(_normalized_payload()).event_metadata()

    assert metadata["source"] == "upload"
    assert metadata["ingestion_job_id"] == "ing-1"
    assert metadata["tenant_id"] == "t_e2e"
    assert metadata["source_document_id"] == "doc_e2e"
    assert metadata["language"] == "vi"
    assert metadata["doc_type"] == "catalog thiáº¿t bá»‹"


def test_legacy_language_field_remains_accepted():
    payload = _normalized_payload()
    payload.pop("lang")
    payload["language"] = "en"

    document = NormalizedDocumentRequest.model_validate(payload)

    assert document.language == "en"


def test_batch_request_accepts_local_uris():
    request = IngestionBatchRequest.model_validate(
        {
            "tenant_id": "t_e2e",
            "kb_id": "kb_e2e",
            "source_uris": ["local://bucket/a.json", "local://bucket/b.json"],
        }
    )
    assert request.batch_id is None


def test_batch_request_generates_a_batch_id_when_none_is_supplied():
    request = IngestionBatchRequest.model_validate(
        {"tenant_id": "t_e2e", "kb_id": "kb_e2e", "source_uris": ["local://bucket/a.json"]}
    )

    generated = request.resolved_batch_id()
    assert generated.startswith("batch-")
    # A supplied batch id must be preserved verbatim so the caller can correlate.
    supplied = IngestionBatchRequest.model_validate(
        {
            "tenant_id": "t_e2e",
            "kb_id": "kb_e2e",
            "source_uris": ["local://bucket/a.json"],
            "batch_id": "batch-mine",
        }
    )
    assert supplied.resolved_batch_id() == "batch-mine"


def test_batch_request_rejects_duplicate_source_uris():
    with pytest.raises(ValidationError) as info:
        IngestionBatchRequest.model_validate(
            {"kb_id": "kb_e2e", "source_uris": ["local://bucket/a.json", "local://bucket/a.json"]}
        )

    assert "must not contain duplicates" in str(info.value)


def test_batch_request_rejects_non_local_uris():
    for uri in ("https://bucket/a.json", "local://bucket", "local:///a.json", "bucket/a.json"):
        with pytest.raises(ValidationError):
            IngestionBatchRequest.model_validate({"kb_id": "kb_e2e", "source_uris": [uri]})


def test_batch_request_enforces_the_batch_bounds():
    with pytest.raises(ValidationError):
        IngestionBatchRequest.model_validate({"kb_id": "kb_e2e", "source_uris": []})
    with pytest.raises(ValidationError):
        IngestionBatchRequest.model_validate(
            {"kb_id": "kb_e2e", "source_uris": [f"local://bucket/{n}.json" for n in range(101)]}
        )


def test_batch_request_validates_the_kb_id():
    with pytest.raises(ValidationError):
        IngestionBatchRequest.model_validate(
            {"kb_id": "not a kb", "source_uris": ["local://bucket/a.json"]}
        )


def test_batch_request_rejects_removed_restore_contract():
    with pytest.raises(ValidationError):
        IngestionBatchRequest.model_validate(
            {
                "kb_id": "kb_e2e",
                "source_uris": ["local://bucket/a.json"],
                "activation_mode": "restore",
            }
        )
