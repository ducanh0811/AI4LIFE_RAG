from fastapi.testclient import TestClient

from packages.main import create_app
from packages.modules.ingestion.api.schemas import NormalizedDocumentRequest
from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.integrations.storage import LocalNormalizedDocumentReader


async def test_markdown_reader_preserves_unicode_and_line_endings(tmp_path):
    text = "# Mạng 😀\r\n\r\nNội dung.\r\n"
    (tmp_path / "file.md").write_bytes(text.encode("utf-8"))
    result = await LocalNormalizedDocumentReader(tmp_path).read("local://file.md")
    assert result == NormalizedDocumentRequest(text=text)


def test_source_catalog_and_preview_confine_paths(tmp_path):
    (tmp_path / "Mạng.md").write_bytes("# Mạng\nNội dung".encode("utf-8"))
    (tmp_path / "secret.env").write_text("not a document")
    app = create_app()
    app.state.container._settings = Settings(data_dir=tmp_path)
    client = TestClient(app)
    response = client.get("/v1/documents/sources")
    assert response.status_code == 200
    assert [item["source_uri"] for item in response.json()["sources"]] == [
        "local://M%E1%BA%A1ng.md"
    ]
    preview = client.get("/v1/documents/source", params={"source_uri": "local://Mạng.md"})
    assert preview.status_code == 200
    assert preview.json()["text"] == "# Mạng\nNội dung"
    for uri in ["local://../README.md", "local://secret.env"]:
        assert client.get("/v1/documents/source", params={"source_uri": uri}).status_code == 422


def test_missing_source_is_404(tmp_path):
    app = create_app()
    app.state.container._settings = Settings(data_dir=tmp_path)
    client = TestClient(app)
    assert (
        client.get("/v1/documents/source", params={"source_uri": "local://missing.md"}).status_code
        == 404
    )
