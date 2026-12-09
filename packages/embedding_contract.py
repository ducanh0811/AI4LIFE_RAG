"""Shared model-specific contract for ingestion and retrieval providers."""

import re

HARRIER_MODEL = "microsoft/harrier-oss-v1-0.6b"
HARRIER_DIMENSION = 1024
HARRIER_QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)

_HARRIER_TOKEN = re.compile(r"(?:^|[/\\_\-:\s])harrier(?:$|[/\\_\-:\s.])", re.IGNORECASE)
_HARRIER_06B_TOKEN = re.compile(r"(?:^|[/\\_\-:\s])0[._]?6b(?:$|[/\\_\-:\s])", re.IGNORECASE)


def is_harrier_model(model: str) -> bool:
    """Match official Harrier IDs as well as local paths and serving aliases."""
    normalized = model.strip()
    return bool(normalized and _HARRIER_TOKEN.search(normalized))


def is_harrier_06b(model: str) -> bool:
    """Identify the 0.6B Harrier variant whose output dimension is fixed at 1024."""
    normalized = model.strip()
    return is_harrier_model(normalized) and bool(_HARRIER_06B_TOKEN.search(normalized))


def query_input(model: str, text: str) -> str:
    if is_harrier_model(model) and not text.startswith(HARRIER_QUERY_PREFIX):
        return HARRIER_QUERY_PREFIX + text
    return text


def validate_dimensions(model: str, vectors: list[list[float]]) -> None:
    if is_harrier_06b(model) and any(len(vector) != HARRIER_DIMENSION for vector in vectors):
        raise ValueError("Harrier 0.6B must return 1024-dimensional embeddings")
