"""A stateless turn. Depends on retrieval's public contract and a model port."""

from typing import Protocol

import httpx
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from packages.modules.chat.context import (
    NO_INFORMATION,
    RETRIEVAL_UNAVAILABLE,
    ChatContextBuilder,
    ChatRunCapture,
)
from packages.modules.retrieval.public import Retriever
from packages.observability import note, stage


class ChatModel(Protocol):
    async def complete(self, *, messages: list[dict[str, str]]) -> str: ...


class ChatService:
    def __init__(self, *, retriever: Retriever, model: ChatModel, context_chars: int = 24000):
        self.retriever = retriever
        self.model = model
        self.context_chars = context_chars

    async def answer(
        self, *, message: str, top_k: int = 8, top_n: int = 50, mode: str = "hybrid",
        capture: ChatRunCapture | None = None,
    ):
        fallback_reason = None
        try:
            with stage("retrieval"):
                options = {"top_n": top_n, "mode": mode} if capture is not None or top_n != 50 or mode != "hybrid" else {}
                passages = await self.retriever.retrieve(message=message, top_k=top_k, **options)
                if capture is not None:
                    capture.retrieval_completed = True
        except (httpx.HTTPError, ResponseHandlingException, UnexpectedResponse, RuntimeError) as error:
            passages = []
            fallback_reason = "retrieval_unavailable"
            if capture is not None:
                capture.retrieval_error = type(error).__name__
        if capture is not None:
            capture.retrieved_passages = list(passages)
        with stage("context"):
            built = ChatContextBuilder().build(passages, message=message, context_chars=self.context_chars)
            citations = built.citations
            if capture is not None:
                capture.supplied_context = built.supplied_context
                capture.messages = [dict(item) for item in built.messages]
        note("returned_chunks", len(citations))
        note("context_chars", built.context_chars)
        if not citations:
            result = {
                "answer": RETRIEVAL_UNAVAILABLE if fallback_reason else NO_INFORMATION,
                "citations": [],
                "used_retrieval": False,
            }
            if fallback_reason:
                result["fallback_reason"] = fallback_reason
            return result
        # Exactly two fresh messages per request; nothing is stored between turns.
        with stage("llm"):
            if capture is not None:
                capture.generation_called = True
            answer = await self.model.complete(messages=built.messages)
            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError("empty model answer")
        if answer.strip() == NO_INFORMATION:
            return {"answer": NO_INFORMATION, "citations": [], "used_retrieval": False}
        result = {"answer": answer, "citations": citations, "used_retrieval": bool(citations)}
        if fallback_reason:
            result["fallback_reason"] = fallback_reason
        return result
