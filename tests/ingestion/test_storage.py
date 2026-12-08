import json

import pytest

from packages.modules.ingestion.integrations.storage import (
    LocalNormalizedDocumentReader,
    PermanentIngestionSourceError,
    resolve_source_path,
)

TEXT = "# Catalog\n\nQuat ly tam CF-200.\n"


def _normalized_payload() -> dict[str, object]:
    return {"text": TEXT}


def test_local_uri_resolves_relative_to_data_directory(tmp_path):
    assert (
        resolve_source_path("local://normalized/my%20file.json", tmp_path)
        == (tmp_path / "normalized" / "my file.json").resolve()
    )


@pytest.mark.parametrize(
    "uri",
    [
        "s3://bucket/a.json",
        "https://host/a.json",
        "file:///etc/passwd",
        "local://",
        "local://normalized/../secret.json",
        "local://normalized/%2e%2e/secret.json",
        "local://normalized/a//b.json",
        "local://normalized/a.json?version=1",
        "local://user:pass@normalized/a.json",
        "local://normalized/a.json#fragment",
        "local://normalized/%5csecret.json",
        "local://normalized/C%3A/secret.json",
    ],
)
def test_invalid_source_paths_are_permanently_rejected(tmp_path, uri):
    with pytest.raises(PermanentIngestionSourceError):
        resolve_source_path(uri, tmp_path)


async def test_reader_validates_a_local_normalized_document(tmp_path):
    folder = tmp_path / "normalized"
    folder.mkdir()
    (folder / "doc.json").write_text(json.dumps(_normalized_payload()), encoding="utf-8")
    document = await LocalNormalizedDocumentReader(tmp_path).read("local://normalized/doc.json")
    assert document.text == TEXT
    assert document.model_dump(exclude_unset=True) == {"text": TEXT}


@pytest.mark.parametrize("payload", [{"text": " "}, {"text": 123}, {"text": TEXT, "unexpected": 1}])
async def test_invalid_minimal_text_input_is_rejected(tmp_path, payload):
    (tmp_path / "normalized").mkdir()
    (tmp_path / "normalized/demo.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(PermanentIngestionSourceError):
        await LocalNormalizedDocumentReader(tmp_path).read("local://normalized/demo.json")


async def test_missing_file_is_a_permanent_error(tmp_path):
    with pytest.raises(PermanentIngestionSourceError, match="does not exist"):
        await LocalNormalizedDocumentReader(tmp_path).read("local://normalized/missing.json")


@pytest.mark.parametrize("raw", [b"invalid json", b"\xff\xfe", b"{}"])
async def test_invalid_file_is_a_permanent_error(tmp_path, raw):
    (tmp_path / "normalized").mkdir()
    (tmp_path / "normalized/doc.json").write_bytes(raw)
    with pytest.raises(PermanentIngestionSourceError):
        await LocalNormalizedDocumentReader(tmp_path).read("local://normalized/doc.json")


async def test_tampered_hash_is_rejected(tmp_path):
    payload = _normalized_payload()
    payload["content_hash"] = "0" * 64
    (tmp_path / "normalized").mkdir()
    (tmp_path / "normalized/doc.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(PermanentIngestionSourceError):
        await LocalNormalizedDocumentReader(tmp_path).read("local://normalized/doc.json")


def test_symlink_cannot_escape_data_directory(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (root / "normalized").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation unavailable on this host")
    with pytest.raises(PermanentIngestionSourceError):
        resolve_source_path("local://normalized/secret.json", root)


async def test_minimal_text_document_identity_survives_content_replacement(tmp_path):
    folder = tmp_path / "normalized"
    folder.mkdir()
    source = folder / "demo.json"
    source.write_text(json.dumps({"text": "Original content"}), encoding="utf-8")
    reader = LocalNormalizedDocumentReader(tmp_path)
    original = await reader.read("local://normalized/demo.json")
    source.write_text(json.dumps({"text": "Replacement content"}), encoding="utf-8")
    replacement = await reader.read("local://normalized/demo.json")
    assert original.text == "Original content"
    assert replacement.text == "Replacement content"
