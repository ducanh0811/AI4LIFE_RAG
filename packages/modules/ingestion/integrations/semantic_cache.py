"""Atomic validated LLM results, keyed by source and generation configuration."""

import json
import os
import re
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from packages.llm_json import JsonLLMResult


class SemanticCache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, key):
        if not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError("Invalid semantic cache key")
        return self.root / f"{key}.json"

    def get(self, key: str) -> dict | None:
        try:
            data = json.loads(self._path(key).read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            return None
        if not isinstance(data, dict) or data.get("complete") is not True or data.get("schema") != 1:
            return None
        return data.get("result") if isinstance(data.get("result"), dict) else None

    def put(self, key: str, result: dict) -> None:
        path = self._path(key)
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps({
                "schema": 1, "complete": True, "result": result,
            }, ensure_ascii=False), encoding="utf-8")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


class CachedJsonLLMClient:
    def __init__(self, client, *, cache: SemanticCache, source_hash: str, profile: str):
        self.client = client
        self.cache = cache
        self.source_hash = source_hash
        self.profile = profile
        self.cache_hits = 0

    @property
    def config(self):
        return self.client.config

    @property
    def calls(self):
        return self.client.calls

    async def complete_json(self, *, messages, schema, validator=None):
        key = sha256(json.dumps({
            "source_hash": self.source_hash, "profile": self.profile,
            "model": self.config.model, "endpoint": self.config.base_url,
            "max_tokens": self.config.max_tokens, "messages": messages,
            **({"enable_thinking": self.config.enable_thinking}
               if self.config.enable_thinking is not None else {}),
            "schema": schema.model_json_schema(),
        }, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        cached = self.cache.get(key)
        if cached is not None:
            try:
                value = schema.model_validate(cached)
                if validator:
                    validator(value)
            except (ValueError, TypeError):
                pass
            else:
                self.cache_hits += 1
                return JsonLLMResult(value, {"prompt_tokens": 0, "completion_tokens": 0,
                                             "total_tokens": 0}, self.config.model, 0, cached=True)
        result = await self.client.complete_json(messages=messages, schema=schema, validator=validator)
        self.cache.put(key, result.value.model_dump(mode="json"))
        return result

    async def close(self):
        await self.client.close()
