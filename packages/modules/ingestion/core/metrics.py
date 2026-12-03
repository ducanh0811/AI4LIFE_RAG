"""Low-cardinality Prometheus metrics emitted by the ingestion pipeline."""

from prometheus_client import Counter

chunk_fallback_total = Counter(
    "ingestion_chunk_fallback",
    "Markdown blocks routed through the generic fallback splitter.",
    ("reason", "original_candidate_type"),
)


def record_chunk_fallback(*, reason: str, original_candidate_type: str) -> None:
    """Record one block fallback without putting document IDs in metric labels."""
    chunk_fallback_total.labels(
        reason=reason,
        original_candidate_type=original_candidate_type,
    ).inc()
