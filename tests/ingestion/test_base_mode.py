from packages.main import create_app
from packages.modules.ingestion.core.config import Settings


def test_prod_settings_do_not_require_application_authentication():
    settings = Settings()
    assert "service_api_key" not in type(settings).model_fields


def test_base_api_does_not_publish_acl_or_session_lifecycle_routes():
    paths = create_app().openapi()["paths"]
    assert not any("acl" in path for path in paths)
    assert not any("delete" in methods for methods in paths.values())


def test_api_does_not_publish_document_version_or_restore_contracts():
    schema = create_app().openapi()
    assert not any("version" in path or "restore" in path for path in schema["paths"])
    removed_fields = {
        "document_version_id",
        "file_version_id",
        "version_sequence",
        "activation_mode",
    }
    for model in schema["components"]["schemas"].values():
        assert not removed_fields.intersection(model.get("properties", {}))
