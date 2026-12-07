import pytest
from pydantic import ValidationError

from packages.modules.ingestion.api.schemas import NormalizedDocumentRequest


def test_text_is_the_complete_public_document_contract():
    request = NormalizedDocumentRequest.model_validate({"text": "# Catalog"})
    assert request.model_dump() == {"text": "# Catalog"}
    assert set(request.model_json_schema()["properties"]) == {"text"}


@pytest.mark.parametrize("text", ["", " \n", None, 12])
def test_non_text_or_blank_input_is_rejected(text):
    with pytest.raises(ValidationError):
        NormalizedDocumentRequest.model_validate({"text": text})


@pytest.mark.parametrize("field", ["tenant_id", "kb_id", "document_id", "document_version_id", "schema_version", "metadata", "normalized", "source", "unexpected"])
def test_removed_metadata_is_rejected(field):
    with pytest.raises(ValidationError):
        NormalizedDocumentRequest.model_validate({"text": "Content", field: "legacy"})
