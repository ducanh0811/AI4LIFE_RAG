from packages.modules.ingestion.domain.indexing_operations import (
    IndexingOperationState,
    IndexingStageState,
)
from packages.modules.ingestion.integrations.redis_operations import RedisIndexingOperationStore


class HashRedis:
    """Minimal hash/pipeline boundary; transitions remain production store code."""

    def __init__(self, data):
        self.data = dict(data)
        self.ttl = None
        self.pending = []

    async def exists(self, key):
        return bool(self.data)

    async def hgetall(self, key):
        return dict(self.data)

    def pipeline(self, transaction=True):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    def hset(self, key, mapping):
        self.pending.append(lambda: self.data.update(mapping))

    def hincrby(self, key, field, increment):
        self.pending.append(
            lambda: self.data.update({field: str(int(self.data.get(field, 0)) + increment)})
        )

    def expire(self, key, ttl):
        self.pending.append(lambda: setattr(self, "ttl", ttl))

    async def execute(self):
        for command in self.pending:
            command()
        self.pending.clear()


async def test_scheduled_retry_releases_worker_lease_and_retains_durable_write_checkpoints():
    client = HashRedis(
        {
            "operation_id": "job",
            "state": "processing",
            "lease_owner": "old-execution",
            "lease_expires_at": "9999999999",
            "qdrant_state": "completed",
            "neo4j_projection_state": "pending",
            "document_id": "doc",
            "attempt_count": "1",
            "kb_id": "kb",
            "source_uri": "local://bucket/doc.json",
        }
    )
    store = RedisIndexingOperationStore(
        redis_url="redis://unused",
        checkpoint_ttl_seconds=120,
        completed_ttl_seconds=60,
    )
    store._client = client
    await store.record_retryable_failure(operation_id="job", error=TimeoutError("Neo4j timeout"))
    operation = await store.get(operation_id="job")
    assert operation.state is IndexingOperationState.PENDING
    assert operation.qdrant_state is IndexingStageState.COMPLETED
    assert operation.neo4j_projection_state is IndexingStageState.PENDING
    assert operation.document_id == "doc"
    assert operation.attempt_count == 2
    assert client.data["lease_owner"] == ""
    assert client.data["lease_expires_at"] == "0"
    assert client.ttl == 120
