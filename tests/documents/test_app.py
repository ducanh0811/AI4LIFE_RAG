from fastapi.testclient import TestClient

from packages.main import app


def test_placeholder_is_healthy_but_does_not_claim_to_process_pdf():
    with TestClient(app) as client:
        assert client.get("/v1/document-processing/status").json() == {
            "mode": "placeholder",
            "pdf_processing": False,
        }
        for path in ["/v1/documents", "/v1/extract"]:
            response = client.post(path, files={"file": ("test.pdf", b"%PDF-1.7")})
            assert response.status_code == 501
            assert response.json()["detail"]["code"] == "pdf_processing_not_implemented"
