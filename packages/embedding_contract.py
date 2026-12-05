"""Shared model-specific contract for ingestion and retrieval providers."""

HARRIER_MODEL = "microsoft/harrier-oss-v1-0.6b"
HARRIER_DIMENSION = 1024
HARRIER_QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)


def query_input(model: str, text: str) -> str:
    return HARRIER_QUERY_PREFIX + text if model == HARRIER_MODEL else text


def validate_dimensions(model: str, vectors: list[list[float]]) -> None:
    if model == HARRIER_MODEL and any(len(vector) != HARRIER_DIMENSION for vector in vectors):
        raise ValueError("Harrier 0.6B must return 1024-dimensional embeddings")
