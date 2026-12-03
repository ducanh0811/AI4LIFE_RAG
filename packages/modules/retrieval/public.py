"""Public retrieval contract. Other modules use this seam, not its adapters."""

from typing import Protocol

from packages.modules.retrieval.domain.models import RetrievedPassage


class Retriever(Protocol):
    async def retrieve(
        self,
        *,
        message: str,
        top_k: int = 8,
        top_n: int = 50,
        mode: str = "hybrid",
    ) -> list[RetrievedPassage]: ...
