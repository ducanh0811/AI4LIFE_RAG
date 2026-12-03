"""Deterministic passage ordering for long-context prompts."""

from __future__ import annotations

from packages.modules.retrieval.domain.models import RetrievedPassage


def reorder_for_long_context(
    passages: list[RetrievedPassage],
) -> list[RetrievedPassage]:
    """Move the most relevant passages toward the two context boundaries.

    The input is expected to be ordered by descending relevance. Odd-ranked
    passages stay at the front while even-ranked passages are reversed onto the
    back. For ranks 1..8 this produces ``1, 3, 5, 7, 8, 6, 4, 2``: the best
    passage is first and the second-best is last, keeping weaker evidence in the
    middle where long-context models tend to attend less reliably.

    Passage objects are not copied or mutated, so scores, provenance, neighbor
    text, and citation metadata remain attached to the same passage.
    """
    if len(passages) < 3:
        return list(passages)

    front = passages[::2]
    back = reversed(passages[1::2])
    return [*front, *back]
