"""Embed -> hybrid search -> rerank -> reorder. No ACL or KEV."""

import asyncio

from packages.modules.retrieval.domain.models import RetrievedPassage
from packages.modules.retrieval.services.document_reorder import reorder_for_long_context
from packages.observability import note, stage


class RetrievalPipeline:
    def __init__(self, *, embedder, searcher, reranker, tenant_id, kb_ids, reorder=True):
        self.embedder = embedder
        self.searcher = searcher
        self.reranker = reranker
        self.tenant_id = tenant_id
        self.kb_ids = kb_ids
        self.reorder = reorder

    async def retrieve(self, *, message, kb_ids=None, top_k=8, top_n=50, mode="hybrid"):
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
        selected_kbs = self.kb_ids if kb_ids is None else kb_ids
        # KB IDs select indexed data; no user, agent or access-grant lookup occurs.
        with stage("search"):
            hits = []
            for kb in dict.fromkeys(selected_kbs):
                hits.extend(
                    await self.searcher.search(
                        collection=self.tenant_id,
                        dense_vector=vector,
                        query_text=message,
                        tenant_id=self.tenant_id,
                        document_ids=None,
                        extra_filters={"kb_id": kb},
                        top_n=top_n,
                        mode=mode,
                    )
                )
            hits.sort(key=lambda item: (-item.score, item.id))
        passages = []
        seen = set()
        for hit in hits:
            p = hit.payload
            if hit.id in seen:
                continue
            seen.add(hit.id)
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
                    doc_id=p.get("document_id"),
                    kb_id=p.get("kb_id"),
                    score=hit.score,
                    text=text,
                    heading_path=p.get("heading_path") or [],
                    source_uri=p.get("source_uri"),
                    doc_title=p.get("doc_title"),
                    ordinal=p.get("ordinal"),
                    token_count=p.get("token_count"),
                    metadata=p,
                    score_provenance={"final_method": mode, "search_score": hit.score},
                )
            )
            if len(passages) == top_n:
                break
        with stage("rerank"):
            ranked = await self.reranker.rerank(query=message, passages=passages, top_k=top_k)
        with stage("reorder"):
            result = reorder_for_long_context(ranked) if self.reorder else ranked
        note("search_hits", len(hits))
        note("returned_chunks", len(result))
        return result
