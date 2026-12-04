"""OpenRouter and read-only access to the ingestion collection."""

from __future__ import annotations

import httpx

from packages.modules.retrieval.domain.models import RetrievedPassage
from packages.modules.retrieval.integrations.hybrid import QdrantHybridSearcher

DEFAULT_MODEL = "qwen/qwen3.5-4b"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


class ModelUnavailable(RuntimeError):
    pass


class OpenRouter:
    def __init__(
        self, *, api_key: str, model: str = DEFAULT_MODEL, base_url: str = DEFAULT_BASE_URL,
        reasoning: bool | None = False, json_mode: bool = True, max_tokens: int = 512,
        timeout: float = 60, transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.reasoning = reasoning
        self.json_mode = json_mode
        self.max_tokens = max_tokens
        self._missing_api_key = self.base_url == DEFAULT_BASE_URL and not api_key
        self.client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=timeout,
            transport=transport,
        )

    async def complete(self, messages: list[dict[str, str]]) -> str:
        if self._missing_api_key:
            raise ModelUnavailable("Thiếu OPENROUTER_API_KEY trong cấu hình backend.")
        body = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens}
        # None để endpoint tự điều khiển thinking. False gửi yêu cầu tắt thinking.
        if self.reasoning is not None:
            body["reasoning"] = {"enabled": self.reasoning}
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        response = await self.client.post(f"{self.base_url}/chat/completions", json=body)
        if response.status_code == 404 or (
            response.status_code == 400 and "not a valid model id" in response.text.lower()
        ):
            raise ModelUnavailable(
                f"Không tìm thấy model {self.model}. Kiểm tra OPENROUTER_MODEL ở backend."
            )
        response.raise_for_status()
        try:
            item = response.json()["choices"][0]
            content = item["message"]["content"]
            if item.get("finish_reason") == "length" or not isinstance(content, str):
                raise ValueError("truncated or non-text completion")
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("provider returned no usable completion") from exc
        return content

    async def close(self) -> None:
        await self.client.aclose()


class LinkedChunks:
    def __init__(self, *, searcher: QdrantHybridSearcher, collection: str):
        self.searcher = searcher
        self.collection = collection

    async def expand(self, anchor: RetrievedPassage) -> list[RetrievedPassage]:
        # Dùng cả lần ingest và nguồn để tránh lấy nhầm chunk có ID trùng.
        job = anchor.metadata.get("ingestion_job_id")
        source = anchor.source_uri
        if not job or not source:
            return []
        result = []
        seen = {anchor.chunk_id}
        # Ưu tiên một đoạn trước và một đoạn sau. Xét cha nếu chưa đủ hai hit hợp lệ.
        for field in ("previous_chunk_id", "next_chunk_id", "parent_chunk_id"):
            if len(result) == 2:
                break
            chunk_id = anchor.metadata.get(field)
            if not chunk_id or chunk_id in seen:
                continue
            hit = await self.searcher.lookup_chunk(
                collection=self.collection, chunk_id=chunk_id,
                ingestion_job_id=job, source_uri=source,
            )
            if hit is None:
                continue
            p = hit.payload
            text = p.get("source_text")
            heading = p.get("heading_path") or []
            if not isinstance(text, str) or not text.strip():
                continue
            # Chunk kề phải cùng heading nếu biết heading của anchor. Cha có thể thuộc mục cao hơn.
            if field != "parent_chunk_id" and anchor.heading_path and heading != anchor.heading_path:
                continue
            seen.add(chunk_id)
            result.append(RetrievedPassage(
                chunk_id=chunk_id, score=hit.score, text=text,
                heading_path=heading, source_uri=source, metadata=p,
            ))
        return result
