"""Context packing with strict character budget, deduplication and clean 6-field items."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from packages.modules.retrieval.domain.models import RetrievedPassage


@dataclass
class Context:
    passages: dict[str, RetrievedPassage]
    prompt_items: list[dict]


def pack_context(passages: Sequence[RetrievedPassage], budget: int) -> Context:
    packed = Context({}, [])
    seen: set[tuple[object, object, str]] = set()
    # Giới hạn theo ký tự JSON. Giới hạn từng đoạn giúp chừa chỗ cho các nguồn khác.
    per_passage = min(6000, budget // 3)
    for passage in passages:
        identity = (passage.metadata.get("ingestion_job_id"), passage.source_uri, passage.chunk_id)
        if identity in seen or not passage.text.strip():
            continue
        if budget <= 0:
            break
        key = f"E{len(packed.passages) + 1}"
        item: dict[str, object] = {"id": key, "heading": passage.heading_path}
        if pages := passage.metadata.get("pages"):
            item["pages"] = pages
        if content_type := passage.metadata.get("content_type"):
            item["type"] = content_type
        if title := passage.metadata.get("title"):
            item["title"] = title
        item["text"] = ""
        overhead = len(json.dumps(item, ensure_ascii=False)) + 2
        available = min(per_passage, budget - overhead)
        if available <= 0:
            continue
        text = passage.text[:available]
        while len(json.dumps(text, ensure_ascii=False)) - 2 > available:
            text = text[: len(text) // 2]
        if not text.strip():
            continue
        seen.add(identity)
        item["text"] = text
        budget -= len(json.dumps(item, ensure_ascii=False)) + 2
        packed.passages[key] = passage
        packed.prompt_items.append(item)
    return packed
