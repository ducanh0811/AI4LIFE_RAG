"""Qdrant adapter for idempotently persisting named dense and sparse vectors."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from qdrant_client import QdrantClient, models

from packages.logging import get_logger
from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.services.indexing.index_point_builder import IndexPoint

logger = get_logger(__name__)

_DENSE_VECTOR_NAME = "dense"
_SPARSE_VECTOR_NAME = "bm25"
_PAYLOAD_KEYWORD_INDEXES = (
    "kb_id",
    "document_id",
    "language",
    "doc_type",
)
# Metadata equality filters remain correct without these optimization indexes.
_OPTIONAL_PAYLOAD_KEYWORD_INDEXES = (
    "tenant_id",
    "chunk_id",
    "parent_chunk_id",
)
_OPTIONAL_PAYLOAD_INTEGER_INDEXES = ("token_count",)


class QdrantVectorAdapter:
    """Create one tenant collection and batch-upsert stable hybrid points."""

    def __init__(self, *, client: Any, collection_name: str, batch_size: int = 100) -> None:
        if batch_size <= 0:
            raise ValueError("Qdrant batch_size must be positive")
        self._client = client
        self._collection_name = collection_name
        self._batch_size = batch_size

    @classmethod
    def from_settings(
        cls, settings: Settings, *, collection_name: str | None = None
    ) -> QdrantVectorAdapter:
        return cls(
            client=QdrantClient(
                host=settings.qdrant_host,
                port=settings.qdrant_http_port,
                grpc_port=settings.qdrant_grpc_port,
                api_key=settings.qdrant_api_key,
                timeout=settings.qdrant_timeout_seconds,
            ),
            collection_name=collection_name or settings.qdrant_collection_name,
            batch_size=settings.qdrant_batch_size,
        )

    def verify_connection(self) -> None:
        """Run a read-only server probe without creating a collection."""
        self._client.get_collections()

    def clear_collection(self) -> None:
        """Delete only this adapter's configured collection, if it exists."""
        if self._client.collection_exists(self._collection_name):
            self._client.delete_collection(self._collection_name)

    def delete_knowledge_base(self, *, kb_id: str) -> None:
        """Delete every point of one KB from this tenant-scoped collection.

        Used to purge an ephemeral chat-attachment KB. The tenant collection and
        all other KBs are left untouched (kb_id is a payload filter, not a
        collection).
        """
        if not self._client.collection_exists(self._collection_name):
            return
        self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="kb_id",
                            match=models.MatchValue(value=kb_id),
                        ),
                    ]
                )
            ),
            wait=True,
        )

    def delete_document(
        self,
        *,
        kb_id: str,
        document_id: str,
        operation_id: str | None = None,
    ) -> None:
        """Delete document points, optionally restricted to one ingestion job."""
        if not self._client.collection_exists(self._collection_name):
            return
        conditions = [
            models.FieldCondition(key="kb_id", match=models.MatchValue(value=kb_id)),
            models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
        ]
        if operation_id is not None:
            conditions.append(
                models.FieldCondition(
                    key="ingestion_job_id",
                    match=models.MatchValue(value=operation_id),
                )
            )
        self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.FilterSelector(filter=models.Filter(must=conditions)),
            wait=True,
        )

    def upsert(self, index_points: Sequence[IndexPoint]) -> None:
        """Ensure schema/indexes then upsert points in deterministic batches."""
        if not index_points:
            return
        dense_dimension = self._dense_dimension(index_points)
        self.ensure_collection(dense_dimension)
        documents = {
            (str(point.payload["kb_id"]), str(point.payload["document_id"]))
            for point in index_points
        }
        for kb_id, document_id in sorted(documents):
            self.delete_document(kb_id=kb_id, document_id=document_id)
        for batch in self._batches(index_points, self._batch_size):
            self._client.upsert(
                collection_name=self._collection_name,
                points=[self._to_qdrant_point(point) for point in batch],
                wait=True,
            )

    def ensure_collection(self, dense_dimension: int) -> None:
        """Create or validate a hybrid collection and its filter indexes."""
        if dense_dimension <= 0:
            raise ValueError("Qdrant dense vector dimension must be positive")
        if self._client.collection_exists(self._collection_name):
            self._validate_collection(dense_dimension)
        else:
            try:
                self._client.create_collection(
                    collection_name=self._collection_name,
                    vectors_config={
                        _DENSE_VECTOR_NAME: models.VectorParams(
                            size=dense_dimension,
                            distance=models.Distance.COSINE,
                        )
                    },
                    sparse_vectors_config={
                        _SPARSE_VECTOR_NAME: models.SparseVectorParams(
                            modifier=models.Modifier.IDF
                        ),
                    },
                )
            except Exception:
                # Another worker may have created the tenant collection after our
                # initial existence check. Validate its schema before proceeding.
                if not self._client.collection_exists(self._collection_name):
                    raise
                self._validate_collection(dense_dimension)
        existing_indexes = set(
            (self._client.get_collection(self._collection_name).payload_schema or {}).keys()
        )
        for field_name in _PAYLOAD_KEYWORD_INDEXES:
            if field_name in existing_indexes:
                continue
            self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )
        for field_name in _OPTIONAL_PAYLOAD_KEYWORD_INDEXES:
            if field_name in existing_indexes:
                continue
            try:
                self._client.create_payload_index(
                    collection_name=self._collection_name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
            except Exception as exc:
                logger.warning(
                    "qdrant.optional_payload_index.skipped",
                    collection_name=self._collection_name,
                    field_name=field_name,
                    error_type=type(exc).__name__,
                )
        for field_name in _OPTIONAL_PAYLOAD_INTEGER_INDEXES:
            if field_name in existing_indexes:
                continue
            try:
                self._client.create_payload_index(
                    collection_name=self._collection_name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.INTEGER,
                    wait=True,
                )
            except Exception as exc:
                logger.warning(
                    "qdrant.optional_payload_index.skipped",
                    collection_name=self._collection_name,
                    field_name=field_name,
                    error_type=type(exc).__name__,
                )

    def _validate_collection(self, expected_dense_dimension: int) -> None:
        collection = self._client.get_collection(self._collection_name)
        params = collection.config.params
        dense_vectors = params.vectors
        sparse_vectors = params.sparse_vectors
        dense_config = (
            dense_vectors.get(_DENSE_VECTOR_NAME) if isinstance(dense_vectors, dict) else None
        )
        sparse_config = (
            sparse_vectors.get(_SPARSE_VECTOR_NAME) if isinstance(sparse_vectors, dict) else None
        )
        if dense_config is None or dense_config.size != expected_dense_dimension:
            raise ValueError(
                "existing Qdrant collection has an incompatible dense vector dimension"
            )
        if dense_config.distance != models.Distance.COSINE:
            raise ValueError("existing Qdrant collection dense vector must use Cosine distance")
        if sparse_config is None:
            raise ValueError("existing Qdrant collection is missing sparse vector 'bm25'")

    @staticmethod
    def _dense_dimension(index_points: Sequence[IndexPoint]) -> int:
        dimension = len(index_points[0].dense_vector)
        if dimension == 0:
            raise ValueError("Qdrant dense vector must not be empty")
        if any(len(point.dense_vector) != dimension for point in index_points[1:]):
            raise ValueError("all Qdrant dense vectors in one upsert must have the same dimension")
        return dimension

    @staticmethod
    def _to_qdrant_point(index_point: IndexPoint) -> models.PointStruct:
        return models.PointStruct(
            id=index_point.id,
            vector={
                _DENSE_VECTOR_NAME: list(index_point.dense_vector),
                _SPARSE_VECTOR_NAME: models.Document(
                    text=index_point.sparse_text,
                    model="qdrant/bm25",
                ),
            },
            payload=index_point.payload,
        )

    @staticmethod
    def _batches(items: Sequence[IndexPoint], batch_size: int) -> Iterable[Sequence[IndexPoint]]:
        for start in range(0, len(items), batch_size):
            yield items[start : start + batch_size]
