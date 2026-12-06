"""Embed -> hybrid search -> top-k in search order. No reranker, ACL or KEV."""

import asyncio

from packages.modules.retrieval.domain.models import RetrievedPassage
from packages.observability import note, stage


class RetrievalPipeline:
    def __init__(self, *, embedder, searcher, collection_name, artifacts=None):
        self.embedder = embedder
        self.searcher = searcher
        self.collection_name = collection_name
        self.artifacts = artifacts

    async def retrieve(self, *, message, top_k=8, top_n=50, mode="hybrid"):
        generation = self.artifacts.require_ready() if self.artifacts else None
        if mode not in {"dense", "sparse", "hybrid"}:
            raise ValueError("unsupported search mode")
        if not 1 <= top_k <= 50 or not top_k <= top_n <= 500:
            raise ValueError("require 1 <= top_k <= top_n <= 500 and top_k <= 50")
        with stage("query_embedding"):
            vector = (
                []
                if mode == "sparse"
                else await asyncio.to_thread(self.embedder.embed_query, message)
            )
        with stage("search"):
            hits = await self.searcher.search(
                collection=self.collection_name,
                dense_vector=vector,
                query_text=message,
                top_n=top_n,
                mode=mode,
            )
            hits.sort(key=lambda item: (-item.score, item.id))
        passages = []
        for hit in hits:
            p = hit.payload
            text = next(
                (
                    p[key]
                    for key in ("source_text", "search_text", "text")
                    if isinstance(p.get(key), str) and p[key].strip()
                ),
                "",
            )
            if not text:
                continue
            passages.append(
                RetrievedPassage(
                    chunk_id=p.get("chunk_id", hit.id),
                    score=hit.score,
                    text=text,
                    heading_path=p.get("heading_path") or [],
                    source_uri=p.get("source_uri"),
                    ordinal=p.get("ordinal"),
                    token_count=p.get("token_count"),
                    metadata=p,
                    score_provenance={"final_method": mode, "search_score": hit.score},
                )
            )
            if len(passages) == top_n:
                break
        result = passages[:top_k]
        note("search_hits", len(hits))
        note("returned_chunks", len(result))
        if self.artifacts:
            self.artifacts.require_ready(expected_job=generation)
        return result
