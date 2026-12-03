"""Explicit demo-data upload while PDF processing is a placeholder."""

import argparse
import json
from uuid import uuid4

import httpx

from packages.config import Settings
from packages.modules.ingestion.core.config import get_settings
from packages.modules.ingestion.integrations.storage import resolve_source_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True, help="Markdown content to index")
    parser.add_argument("--kb-id", default="default")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    if not args.text.strip():
        parser.error("--text cannot be blank")
    settings = get_settings()
    tenant = Settings().tenant_id
    identity = str(uuid4())
    source_uri = f"local://normalized/demo/{identity}.json"
    path = resolve_source_path(source_uri, settings.data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"text": args.text}, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)
    response = httpx.post(
        args.api_url.rstrip("/") + "/v1/documents/ingestion-jobs",
        json={
            "tenant_id": tenant,
            "kb_id": args.kb_id,
            "source_uris": [source_uri],
        },
        timeout=30,
    )
    response.raise_for_status()
    print(json.dumps(response.json(), indent=2))


if __name__ == "__main__":
    main()
