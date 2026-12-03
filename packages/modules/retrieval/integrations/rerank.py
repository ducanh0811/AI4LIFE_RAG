"""Reranker integrations (pipeline step 4, optional).

``IdentityReranker`` keeps the fused order (used offline / when rerank is off).
``HttpReranker`` calls a cross-encoder rerank endpoint — the deployment target runs
vLLM's ``Qwen/Qwen3-VL-Reranker-8B`` behind ``POST /v1/rerank``:

    request  -> {"model", "query", "documents": [str, ...], "top_n": int}
    response -> {"results": [{"index": int, "relevance_score": float,
                              "document": {"text": str}}, ...], "usage": {...}}

``results`` is ordered best-first and ``index`` points back into the submitted
``documents`` array, which is how scores are re-attached to the passages.
"""

from __future__ import annotations

from dataclasses import replace

import httpx

from packages.logging import get_logger
from packages.modules.retrieval.domain.models import RetrievedPassage
from packages.observability import note

logger = get_logger(__name__)


class IdentityReranker:
    """No-op reranker: preserves fused order and trims to ``top_k``."""

    async def rerank(
        self,
        *,
        query: str,
        passages: list[RetrievedPassage],
        top_k: int,
    ) -> list[RetrievedPassage]:
        return passages[:top_k]


class HttpReranker:
    """Cross-encoder rerank over HTTP.

    Fails **open**: rerank is a quality refinement, not an access decision, so a
    reranker outage falls back to the fused order rather than failing the query.
    The base runtime uses collection/KB data selection without access checks.
    """

    def __init__(
        self,
        *,
        url: str,
        model: str,
        timeout_seconds: float = 60.0,
        max_document_chars: int = 2000,
        api_key: str = "",
        transport=None,
    ) -> None:
        self._url = url
        self._model = model
        self._timeout = timeout_seconds
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._transport = transport
        # The reranker has a bounded context (max_model_len 2048 on the deployed
        # model), so each query+document pair must stay small. Truncation affects
        # only what is scored, never the text returned to the caller.
        self._max_document_chars = max_document_chars

    async def rerank(
        self,
        *,
        query: str,
        passages: list[RetrievedPassage],
        top_k: int,
    ) -> list[RetrievedPassage]:
        if not passages:
            return []

        documents = [(passage.text or "")[: self._max_document_chars] for passage in passages]
        body = {
            "model": self._model,
            "query": query,
            "documents": documents,
            "top_n": min(top_k, len(documents)),
        }
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, headers=self._headers, transport=self._transport
            ) as client:
                response = await client.post(self._url, json=body)
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            note("rerank_fallback", True)
            logger.warning("rerank.failed", url=self._url, error=str(exc))
            return passages[:top_k]

        ordered = self._reorder(payload, passages)
        if not ordered:
            note("rerank_fallback", True)
            logger.warning("rerank.empty_results", url=self._url)
            return passages[:top_k]
        logger.info("rerank.done", candidates=len(passages), returned=len(ordered))
        return ordered[:top_k]

    @staticmethod
    def _reorder(
        payload: dict,
        passages: list[RetrievedPassage],
    ) -> list[RetrievedPassage]:
        results = payload.get("results") or []
        ordered: list[RetrievedPassage] = []
        seen: set[int] = set()
        for item in results:
            index = item.get("index")
            if not isinstance(index, int) or index in seen or not 0 <= index < len(passages):
                continue
            seen.add(index)
            passage = passages[index]
            score = item.get("relevance_score")
            if isinstance(score, (int, float)):
                passage = replace(
                    passage,
                    score=float(score),
                    score_provenance={
                        **passage.score_provenance,
                        "rerank_score": float(score),
                        "final_method": "rerank",
                    },
                )
            ordered.append(passage)
        return ordered
