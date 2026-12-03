"""Reranker tests.

The payloads mirror the live vLLM Qwen3-VL-Reranker response captured from
`POST http://<host>:18081/v1/rerank`.
"""

import httpx
import pytest

from packages.modules.retrieval.domain.models import RetrievedPassage
from packages.modules.retrieval.integrations.rerank import HttpReranker, IdentityReranker


def _passages() -> list[RetrievedPassage]:
    return [
        RetrievedPassage(
            chunk_id="c1",
            doc_id="d1",
            kb_id="kb",
            score=0.90,
            text="test1",
            heading_path=[],
        ),
        RetrievedPassage(
            chunk_id="c2",
            doc_id="d1",
            kb_id="kb",
            score=0.80,
            text="test2",
            heading_path=[],
        ),
        RetrievedPassage(
            chunk_id="c3",
            doc_id="d1",
            kb_id="kb",
            score=0.70,
            text="test3",
            heading_path=[],
        ),
    ]


# Real response shape observed from the deployed reranker.
_LIVE_RESPONSE = {
    "id": "score-a735bf72de53ec26",
    "model": "Qwen/Qwen3-VL-Reranker-8B",
    "usage": {"prompt_tokens": 207, "total_tokens": 207},
    "results": [
        {
            "index": 1,
            "document": {"text": "test2", "multi_modal": None},
            "relevance_score": 0.19454921782016754,
        },
        {
            "index": 0,
            "document": {"text": "test1", "multi_modal": None},
            "relevance_score": 0.18472427129745483,
        },
    ],
}


class _FakeAsyncClient:
    """Minimal httpx.AsyncClient stand-in capturing the outbound request."""

    def __init__(self, *, payload=None, error: Exception | None = None, captured=None):
        self._payload = payload
        self._error = error
        self._captured = captured

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def post(self, url: str, json: dict):  # noqa: A002 - httpx kwarg name
        if self._captured is not None:
            self._captured["url"] = url
            self._captured["json"] = json
        if self._error is not None:
            raise self._error
        # raise_for_status() requires the originating request on the response.
        return httpx.Response(
            200,
            json=self._payload,
            request=httpx.Request("POST", url),
        )


def _patch_client(monkeypatch, **kwargs) -> None:
    monkeypatch.setattr(httpx, "AsyncClient", lambda **_: _FakeAsyncClient(**kwargs))


async def test_identity_reranker_preserves_order_and_trims():
    passages = _passages()
    result = await IdentityReranker().rerank(query="q", passages=passages, top_k=2)
    assert [p.chunk_id for p in result] == ["c1", "c2"]


async def test_http_reranker_reorders_and_applies_relevance_score(monkeypatch):
    captured: dict = {}
    _patch_client(monkeypatch, payload=_LIVE_RESPONSE, captured=captured)

    reranker = HttpReranker(url="http://rr/v1/rerank", model="Qwen/Qwen3-VL-Reranker-8B")
    result = await reranker.rerank(query="đang test", passages=_passages(), top_k=2)

    # results[] order (index 1 then 0) becomes the returned order.
    assert [p.chunk_id for p in result] == ["c2", "c1"]
    assert result[0].score == pytest.approx(0.19454921782016754)
    assert result[1].score == pytest.approx(0.18472427129745483)

    # Request matches the documented contract.
    assert captured["url"] == "http://rr/v1/rerank"
    assert captured["json"]["model"] == "Qwen/Qwen3-VL-Reranker-8B"
    assert captured["json"]["query"] == "đang test"
    assert captured["json"]["documents"] == ["test1", "test2", "test3"]
    assert captured["json"]["top_n"] == 2


async def test_http_reranker_truncates_documents_to_context_budget(monkeypatch):
    captured: dict = {}
    _patch_client(monkeypatch, payload={"results": []}, captured=captured)

    long_passage = RetrievedPassage(
        chunk_id="c-long",
        doc_id="d",
        kb_id="kb",
        score=0.5,
        text="x" * 5000,
        heading_path=[],
    )
    reranker = HttpReranker(url="http://rr/v1/rerank", model="m", max_document_chars=100)
    await reranker.rerank(query="q", passages=[long_passage], top_k=1)

    assert len(captured["json"]["documents"][0]) == 100


async def test_http_reranker_fails_open_on_transport_error(monkeypatch):
    _patch_client(monkeypatch, error=httpx.ConnectError("reranker down"))

    reranker = HttpReranker(url="http://rr/v1/rerank", model="m")
    result = await reranker.rerank(query="q", passages=_passages(), top_k=2)

    # Falls back to the fused order instead of failing the query.
    assert [p.chunk_id for p in result] == ["c1", "c2"]


async def test_http_reranker_ignores_out_of_range_and_duplicate_indexes(monkeypatch):
    payload = {
        "results": [
            {"index": 2, "relevance_score": 0.9},
            {"index": 2, "relevance_score": 0.8},  # duplicate
            {"index": 99, "relevance_score": 0.7},  # out of range
            {"index": "x", "relevance_score": 0.6},  # wrong type
        ]
    }
    _patch_client(monkeypatch, payload=payload)

    reranker = HttpReranker(url="http://rr/v1/rerank", model="m")
    result = await reranker.rerank(query="q", passages=_passages(), top_k=5)

    assert [p.chunk_id for p in result] == ["c3"]
    assert result[0].score == pytest.approx(0.9)


async def test_http_reranker_returns_empty_for_no_passages(monkeypatch):
    _patch_client(monkeypatch, payload=_LIVE_RESPONSE)
    reranker = HttpReranker(url="http://rr/v1/rerank", model="m")
    assert await reranker.rerank(query="q", passages=[], top_k=3) == []
