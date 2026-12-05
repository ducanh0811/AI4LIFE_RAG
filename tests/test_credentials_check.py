def test_presence_checker_returns_booleans_only(tmp_path, monkeypatch):
    from packages.credentials import credential_presence

    path = tmp_path / ".env"
    path.write_text("LLM_API_KEY=private-value\nEMBEDDING_API_KEY=\n", encoding="utf-8")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("EMBEDDING_API_KEY", "process-secret")
    result = credential_presence(path)
    assert result["LLM_API_KEY"] is True
    assert result["EMBEDDING_API_KEY"] is True
    assert result["QDRANT_API_KEY"] is False
    assert all(type(value) is bool for value in result.values())
    assert "private-value" not in str(result)
    assert "process-secret" not in str(result)
