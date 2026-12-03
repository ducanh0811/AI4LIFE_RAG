"""Redis-backed checkpoint storage for indexing sagas.

The saga checkpoint reuses the Celery Redis instance rather than a separate
database.  A **successful** operation drops its checkpoint (only a short-lived
``completed`` tombstone remains, for status polling and duplicate-delivery
dedup); a **failed / in-flight** operation is kept with a TTL so a Celery retry
resumes at the exact failed step and abandoned checkpoints self-expire.

State transitions that must be atomic across competing workers (claim, resume,
document binding) run as Lua scripts; single-owner updates use plain writes.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from packages.logging import get_logger
from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.domain.indexing_operations import (
    CompensationState,
    IndexingOperation,
    IndexingOperationState,
    IndexingStageState,
    StepRecord,
    upsert_step,
)

logger = get_logger(__name__)

_KEY_PREFIX = "ingestion:op:"

_STAGE_FIELDS = {
    "qdrant": "qdrant_state",
    "neo4j_projection": "neo4j_projection_state",
}

# Create only if absent; if present, the (kb_id, source_uri) must match so an
# operation_id can never be reused for a different indexing source.
_CREATE_OR_RESUME = """
if redis.call('EXISTS', KEYS[1]) == 1 then
  if redis.call('HGET', KEYS[1], 'kb_id') ~= ARGV[2]
     or redis.call('HGET', KEYS[1], 'source_uri') ~= ARGV[3] then
    return redis.error_reply('operation_source_conflict')
  end
  return redis.call('HGETALL', KEYS[1])
end
local clock = redis.call('TIME')
local now_ms = tostring(clock[1] * 1000 + math.floor(clock[2] / 1000))
redis.call('HSET', KEYS[1],
  'operation_id', ARGV[1], 'kb_id', ARGV[2], 'source_uri', ARGV[3],
  'command_payload', ARGV[4], 'state', 'pending',
  'qdrant_state', 'pending', 'neo4j_projection_state', 'pending',
  'document_id', '', 'attempt_count', '0',
  'last_error', '', 'failure_stage', '', 'retryable', '1', 'compensation_state', 'not_required',
  'lease_owner', '', 'lease_expires_at', '0',
  'created_at_epoch_ms', now_ms, 'updated_at_epoch_ms', now_ms)
redis.call('EXPIRE', KEYS[1], ARGV[5])
return redis.call('HGETALL', KEYS[1])
"""

# Single-owner lease. ARGV[1]=lease_token (unique per execution), ARGV[2]=lease
# seconds, ARGV[3]=checkpoint TTL. A 'pending' op is claimable; a 'processing' op
# is claimable only by the current lease owner or once its lease has expired
# (crash recovery). A concurrent duplicate delivery (different token, live lease)
# is refused, so two Celery tasks for one operation can never run at once.
_CLAIM = """
if redis.call('EXISTS', KEYS[1]) == 0 then return nil end
if redis.call('HGET', KEYS[1], 'retryable') ~= '1' then return nil end
local state = redis.call('HGET', KEYS[1], 'state')
local token = ARGV[1]
local lease_seconds = tonumber(ARGV[2])
local now = tonumber(redis.call('TIME')[1])
if state == 'processing' then
  local owner = redis.call('HGET', KEYS[1], 'lease_owner')
  local expires = tonumber(redis.call('HGET', KEYS[1], 'lease_expires_at') or '0') or 0
  if owner ~= token and now < expires then return nil end
elseif state ~= 'pending' then
  return nil
end
redis.call('HSET', KEYS[1], 'state', 'processing',
  'lease_owner', token, 'lease_expires_at', tostring(now + lease_seconds),
  'updated_at_epoch_ms', tostring(now * 1000))
redis.call('EXPIRE', KEYS[1], ARGV[3])
return redis.call('HGETALL', KEYS[1])
"""

_RECORD_DOCUMENT = """
if redis.call('EXISTS', KEYS[1]) == 0 then return redis.error_reply('operation_not_found') end
local cur = redis.call('HGET', KEYS[1], 'document_id')
if cur ~= false and cur ~= '' and cur ~= ARGV[1] then
  return redis.error_reply('document_conflict')
end
local clock = redis.call('TIME')
local now_ms = tostring(clock[1] * 1000 + math.floor(clock[2] / 1000))
redis.call('HSET', KEYS[1], 'document_id', ARGV[1], 'updated_at_epoch_ms', now_ms)
redis.call('EXPIRE', KEYS[1], ARGV[2])
return redis.call('HGETALL', KEYS[1])
"""

_RETRY_FAILED = """
if redis.call('EXISTS', KEYS[1]) == 0 then return nil end
if redis.call('HGET', KEYS[1], 'retryable') ~= '1' then return nil end
if redis.call('HGET', KEYS[1], 'state') ~= 'failed' then return nil end
local comp = redis.call('HGET', KEYS[1], 'compensation_state')
if comp ~= 'not_required' and comp ~= 'completed' then return nil end
local clock = redis.call('TIME')
local now_ms = tostring(clock[1] * 1000 + math.floor(clock[2] / 1000))
redis.call('HSET', KEYS[1], 'state', 'pending',
  'qdrant_state', 'pending', 'neo4j_projection_state', 'pending',
  'last_error', '', 'failure_stage', '', 'compensation_state', 'not_required',
  'lease_owner', '', 'lease_expires_at', '0', 'updated_at_epoch_ms', now_ms)
redis.call('EXPIRE', KEYS[1], ARGV[1])
return redis.call('HGETALL', KEYS[1])
"""

# Resume a failed job AT the failed step: unlike _RETRY_FAILED this preserves the
# already-completed write-stage flags so the re-run skips them and continues where
# it died. Only when compensation rolled the partial writes back (comp=completed)
# are the write stages reset to a full replay (keeping them would wrongly skip
# writes that were undone). The failed step's own flag is already 'pending'.
_RESUME_FAILED = """
if redis.call('EXISTS', KEYS[1]) == 0 then return nil end
if redis.call('HGET', KEYS[1], 'retryable') ~= '1' then return nil end
if redis.call('HGET', KEYS[1], 'state') ~= 'failed' then return nil end
local comp = redis.call('HGET', KEYS[1], 'compensation_state')
if comp ~= 'not_required' and comp ~= 'completed' then return nil end
local clock = redis.call('TIME')
local now_ms = tostring(clock[1] * 1000 + math.floor(clock[2] / 1000))
if comp == 'completed' then
  redis.call('HSET', KEYS[1],
    'qdrant_state', 'pending', 'neo4j_projection_state', 'pending')
end
redis.call('HSET', KEYS[1], 'state', 'pending',
  'last_error', '', 'failure_stage', '', 'compensation_state', 'not_required',
  'lease_owner', '', 'lease_expires_at', '0', 'updated_at_epoch_ms', now_ms)
redis.call('EXPIRE', KEYS[1], ARGV[1])
return redis.call('HGETALL', KEYS[1])
"""


class RedisIndexingOperationStore:
    """Implements the IndexingOperationStore port on top of Redis."""

    def __init__(
        self,
        *,
        redis_url: str,
        checkpoint_ttl_seconds: int,
        completed_ttl_seconds: int,
        lease_ttl_seconds: int = 3600,
    ) -> None:
        self._redis_url = redis_url
        self._checkpoint_ttl = checkpoint_ttl_seconds
        self._completed_ttl = completed_ttl_seconds
        self._lease_ttl = lease_ttl_seconds
        self._client: Any | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> RedisIndexingOperationStore:
        return cls(
            redis_url=settings.resolved_operation_store_redis_url,
            checkpoint_ttl_seconds=settings.operation_checkpoint_ttl_seconds,
            completed_ttl_seconds=settings.operation_completed_ttl_seconds,
            lease_ttl_seconds=settings.operation_lease_ttl_seconds,
        )

    async def close(self) -> None:
        if self._client is None:
            return
        client, self._client = self._client, None
        # redis-py >=5 exposes aclose(); 4.x uses an async close().
        closer = getattr(client, "aclose", None) or client.close
        await closer()

    async def ping(self) -> None:
        """Cheap connectivity probe for readiness."""
        client = self._ensure_client()
        await client.ping()

    async def get(self, *, operation_id: str) -> IndexingOperation | None:
        client = self._ensure_client()
        data = await client.hgetall(_key(operation_id))
        return _operation_from_hash(operation_id, data) if data else None

    async def create_or_resume(
        self,
        *,
        operation_id: str,
        kb_id: str,
        source_uri: str,
        command_payload: dict[str, object],
    ) -> IndexingOperation:
        flat = await self._eval(
            _CREATE_OR_RESUME,
            operation_id,
            operation_id,
            kb_id,
            source_uri,
            json.dumps(command_payload),
            self._checkpoint_ttl,
            conflict="operation_id cannot be reused for a different indexing source",
        )
        return _operation_from_hash(operation_id, _flat_to_dict(flat))

    async def claim_for_processing(self, *, operation_id: str) -> IndexingOperation | None:
        # A fresh token per execution: a duplicate delivery running concurrently
        # gets a different token and is refused while this lease is live.
        lease_token = uuid.uuid4().hex
        flat = await self._eval(
            _CLAIM, operation_id, lease_token, self._lease_ttl, self._checkpoint_ttl
        )
        if flat is None:
            return None
        return _operation_from_hash(operation_id, _flat_to_dict(flat))

    async def record_document(self, *, operation_id: str, document_id: str) -> IndexingOperation:
        flat = await self._eval(
            _RECORD_DOCUMENT,
            operation_id,
            document_id,
            self._checkpoint_ttl,
            conflict="operation source resolved to a different document",
        )
        return _operation_from_hash(operation_id, _flat_to_dict(flat))

    async def mark_stage(
        self,
        *,
        operation_id: str,
        stage: str,
        state: IndexingStageState = IndexingStageState.COMPLETED,
    ) -> IndexingOperation:
        field = _STAGE_FIELDS.get(stage)
        if field is None:
            raise ValueError(f"unsupported indexing operation stage: {stage}")
        return await self._update(operation_id, {field: str(state)})

    async def mark_completed(
        self,
        *,
        operation_id: str,
        chunk_count: int | None = None,
        qdrant_point_count: int | None = None,
        graph_node_count: int | None = None,
        graph_relationship_count: int | None = None,
    ) -> IndexingOperation:
        """Drop the checkpoint. Keep only a short-lived completed tombstone that
        also carries the result read-model (counts) for status polling."""
        from dataclasses import replace

        client = self._ensure_client()
        key = _key(operation_id)
        created_at = await client.hget(key, "created_at_epoch_ms")
        current = await self.get(operation_id=operation_id)
        if current is None:
            raise KeyError(f"indexing operation not found: {operation_id}")
        completed = replace(
            current,
            state=IndexingOperationState.COMPLETED,
            last_error=None,
            failure_stage=None,
            chunk_count=chunk_count if chunk_count is not None else current.chunk_count,
            qdrant_point_count=(
                qdrant_point_count if qdrant_point_count is not None else current.qdrant_point_count
            ),
            graph_node_count=(
                graph_node_count if graph_node_count is not None else current.graph_node_count
            ),
            graph_relationship_count=(
                graph_relationship_count
                if graph_relationship_count is not None
                else current.graph_relationship_count
            ),
        )
        if self._completed_ttl <= 0:
            await client.delete(key)
            return completed
        async with client.pipeline(transaction=True) as pipe:
            pipe.delete(key)
            tombstone = _tombstone_hash(completed)
            now_ms = str(round(time.time() * 1000))
            tombstone["created_at_epoch_ms"] = created_at or now_ms
            tombstone["updated_at_epoch_ms"] = now_ms
            pipe.hset(key, mapping=tombstone)
            pipe.expire(key, self._completed_ttl)
            await pipe.execute()
        return completed

    async def mark_failed(self, *, operation_id: str, error: Exception, retryable: bool) -> None:
        client = self._ensure_client()
        key = _key(operation_id)
        if not await client.exists(key):
            return
        async with client.pipeline(transaction=True) as pipe:
            pipe.hset(
                key,
                mapping={
                    "state": str(IndexingOperationState.FAILED),
                    "last_error": _error_summary(error),
                    "failure_stage": str(getattr(error, "ingestion_stage", "") or ""),
                    "retryable": "1" if retryable else "0",
                    "updated_at_epoch_ms": str(round(time.time() * 1000)),
                },
            )
            pipe.hincrby(key, "attempt_count", 1)
            pipe.expire(key, self._checkpoint_ttl)
            await pipe.execute()

    async def record_retryable_failure(self, *, operation_id: str, error: Exception) -> None:
        """Release the failed execution's lease so the queued retry can claim it."""
        client = self._ensure_client()
        key = _key(operation_id)
        if not await client.exists(key):
            return
        async with client.pipeline(transaction=True) as pipe:
            pipe.hset(
                key,
                mapping={
                    "state": str(IndexingOperationState.PENDING),
                    "lease_owner": "",
                    "lease_expires_at": "0",
                    "last_error": _error_summary(error),
                    "failure_stage": str(getattr(error, "ingestion_stage", "") or ""),
                    "retryable": "1",
                    "updated_at_epoch_ms": str(round(time.time() * 1000)),
                },
            )
            pipe.hincrby(key, "attempt_count", 1)
            pipe.expire(key, self._checkpoint_ttl)
            await pipe.execute()

    async def mark_compensation(
        self, *, operation_id: str, state: CompensationState
    ) -> IndexingOperation:
        return await self._update(operation_id, {"compensation_state": str(state)})

    async def retry_failed(self, *, operation_id: str) -> IndexingOperation | None:
        flat = await self._eval(_RETRY_FAILED, operation_id, self._checkpoint_ttl)
        if flat is None:
            return None
        return _operation_from_hash(operation_id, _flat_to_dict(flat))

    async def resume_failed(self, *, operation_id: str) -> IndexingOperation | None:
        flat = await self._eval(_RESUME_FAILED, operation_id, self._checkpoint_ttl)
        if flat is None:
            return None
        return _operation_from_hash(operation_id, _flat_to_dict(flat))

    async def record_step(self, *, operation_id: str, step: StepRecord) -> None:
        """Best-effort upsert of one sub-step into the job's timeline.

        Telemetry only: a Redis hiccup here must never fail the ingestion job, so
        all errors are swallowed. The saga checkpoint stages remain authoritative.
        """
        try:
            client = self._ensure_client()
            key = _key(operation_id)
            if not await client.exists(key):
                return
            raw = await client.hget(key, "steps")
            merged = upsert_step(_parse_steps(raw), step)
            mapping: dict[str, str] = {
                "steps": json.dumps(
                    [item.to_dict() for item in merged], ensure_ascii=False, separators=(",", ":")
                ),
                "updated_at_epoch_ms": str(round(time.time() * 1000)),
            }
            async with client.pipeline(transaction=True) as pipe:
                pipe.hset(key, mapping=mapping)
                pipe.expire(key, self._checkpoint_ttl)
                await pipe.execute()
        except Exception as exc:  # noqa: BLE001 - step telemetry is never load-bearing
            logger.debug("ingestion.record_step.failed", operation_id=operation_id, error=str(exc))

    async def _update(self, operation_id: str, mapping: dict[str, str]) -> IndexingOperation:
        client = self._ensure_client()
        key = _key(operation_id)
        if not await client.exists(key):
            raise KeyError(f"indexing operation not found: {operation_id}")
        mapping["updated_at_epoch_ms"] = str(round(time.time() * 1000))
        async with client.pipeline(transaction=True) as pipe:
            pipe.hset(key, mapping=mapping)
            pipe.expire(key, self._checkpoint_ttl)
            await pipe.execute()
        operation = await self.get(operation_id=operation_id)
        if operation is None:
            raise KeyError(f"indexing operation not found: {operation_id}")
        return operation

    async def _eval(
        self, script: str, operation_id: str, *args: object, conflict: str | None = None
    ) -> Any:
        from redis.exceptions import ResponseError

        client = self._ensure_client()
        try:
            return await client.eval(script, 1, _key(operation_id), *args)
        except ResponseError as exc:
            message = str(exc)
            if "conflict" in message and conflict is not None:
                raise ValueError(conflict) from exc
            if "operation_not_found" in message:
                raise KeyError(f"indexing operation not found: {operation_id}") from exc
            raise

    def _ensure_client(self) -> Any:
        if self._client is None:
            import redis.asyncio as redis_asyncio

            self._client = redis_asyncio.from_url(self._redis_url, decode_responses=True)
        return self._client


def _key(operation_id: str) -> str:
    return f"{_KEY_PREFIX}{operation_id}"


def _flat_to_dict(flat: Any) -> dict[str, str]:
    if not flat:
        return {}
    return {flat[i]: flat[i + 1] for i in range(0, len(flat), 2)}


def _parse_steps(raw: object) -> tuple[StepRecord, ...]:
    if not isinstance(raw, str) or not raw.strip():
        return ()
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return ()
    if not isinstance(data, list):
        return ()
    return tuple(StepRecord.from_dict(item) for item in data if isinstance(item, dict))


def _int_to_str(value: int | None) -> str:
    return "" if value is None else str(value)


def _str_to_int(value: str | None) -> int | None:
    value = (value or "").strip()
    return int(value) if value else None


def _tombstone_hash(operation: IndexingOperation) -> dict[str, str]:
    """Minimal record kept after success: enough for status + dedup, no checkpoint."""
    return {
        "operation_id": operation.operation_id,
        "kb_id": operation.kb_id,
        "source_uri": operation.source_uri,
        # Preserve tenant_id so the chunk/graph inspection endpoints can still
        # resolve the Qdrant collection + Neo4j scope after the checkpoint is
        # dropped (a completed job only keeps this tombstone).
        "command_payload": json.dumps(
            {"tenant_id": operation.command_payload.get("tenant_id", "")}
        ),
        "state": str(IndexingOperationState.COMPLETED),
        "document_id": operation.document_id or "",
        "attempt_count": str(operation.attempt_count),
        "last_error": "",
        "failure_stage": "",
        "retryable": "1" if operation.retryable else "0",
        "compensation_state": str(operation.compensation_state),
        "chunk_count": _int_to_str(operation.chunk_count),
        "qdrant_point_count": _int_to_str(operation.qdrant_point_count),
        "graph_node_count": _int_to_str(operation.graph_node_count),
        "graph_relationship_count": _int_to_str(operation.graph_relationship_count),
        # Keep the sub-step timeline + token total on a completed job so the
        # dashboard can still render what happened after the checkpoint is dropped.
        "steps": json.dumps(
            [step.to_dict() for step in operation.steps],
            ensure_ascii=False,
            separators=(",", ":"),
        ),
    }


def _operation_from_hash(operation_id: str, data: dict[str, str]) -> IndexingOperation:
    payload_raw = data.get("command_payload") or "{}"
    payload = json.loads(payload_raw)
    if not isinstance(payload, dict):
        raise ValueError("indexing operation command payload must be a JSON object")
    return IndexingOperation(
        operation_id=data.get("operation_id") or operation_id,
        kb_id=data.get("kb_id", ""),
        source_uri=data.get("source_uri", ""),
        command_payload=payload,
        state=IndexingOperationState(data.get("state", "pending")),
        qdrant_state=IndexingStageState(data.get("qdrant_state", "pending")),
        neo4j_projection_state=IndexingStageState(data.get("neo4j_projection_state", "pending")),
        document_id=data.get("document_id") or None,
        attempt_count=int(data.get("attempt_count") or 0),
        last_error=data.get("last_error") or None,
        failure_stage=data.get("failure_stage") or None,
        retryable=data.get("retryable", "1") == "1",
        compensation_state=CompensationState(data.get("compensation_state", "not_required")),
        chunk_count=_str_to_int(data.get("chunk_count")),
        qdrant_point_count=_str_to_int(data.get("qdrant_point_count")),
        graph_node_count=_str_to_int(data.get("graph_node_count")),
        graph_relationship_count=_str_to_int(data.get("graph_relationship_count")),
        steps=_parse_steps(data.get("steps")),
    )


def _error_summary(error: Exception, limit: int = 800) -> str:
    """Persist a useful but bounded diagnostic, never an unbounded traceback."""
    detail = str(error).strip().replace("\x00", " ")
    text = type(error).__name__ if not detail else f"{type(error).__name__}: {detail}"
    return text[:limit]
