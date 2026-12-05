"""Agentic RAG contract only; no planner, tool execution or model calls yet.

Future flow: plan -> tool_search (hybrid/RRF) -> assess evidence -> optionally
rewrite query / tool_expand_context (Neo4j NEXT and heading_path) -> answer.
The loop must be bounded and each request must own its context and citations.
These are future in-process tool contracts, not an implemented MCP server.
"""

from typing import Literal, Protocol

from packages.modules.retrieval.public import RetrievedPassage


class AgenticTools(Protocol):
    async def tool_search(self, *, query: str, top_k: int) -> list[RetrievedPassage]: ...

    async def tool_expand_context(
        self, *, chunk_id: str, relation: Literal["neighbors", "section"], limit: int
    ) -> list[RetrievedPassage]: ...


class AgenticRAGPipeline:
    """Reserved orchestration entry point. Deliberately unavailable at runtime."""

    async def answer(self, *, message: str, top_k: int = 8) -> dict:
        raise NotImplementedError("Agentic RAG is a placeholder; use the single-pass /v1/chat.")
