import json
from types import SimpleNamespace

import httpx

from packages import seed
from packages.modules.ingestion.integrations.storage import LocalNormalizedDocumentReader


async def test_seed_writes_a_file_the_worker_can_read_and_submits_its_uri(tmp_path, monkeypatch):
    captured = {}

    def submit(url, *, json, timeout):
        captured.update(json)
        return httpx.Response(202, json={"jobs": []}, request=httpx.Request("POST", url))

    monkeypatch.setattr(seed, "get_settings", lambda: SimpleNamespace(data_dir=tmp_path))
    monkeypatch.setattr(seed.httpx, "post", submit)
    monkeypatch.setattr("sys.argv", ["seed", "--text", "# Demo\n\nA document.", "--kb-id", "demo"])
    seed.main()

    document = await LocalNormalizedDocumentReader(tmp_path).read(captured["source_uris"][0])
    assert document.normalized.text == "# Demo\n\nA document."
    assert captured["kb_id"] == "demo"
    assert len(list(tmp_path.rglob("*.json"))) == 1
    assert json.loads(next(tmp_path.rglob("*.json")).read_text(encoding="utf-8")) == {
        "text": "# Demo\n\nA document."
    }
    assert not list(tmp_path.rglob("*.tmp"))
