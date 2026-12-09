"""Durable run artifacts with Redis leases and atomic case-reference commits."""

import json
import os
import re
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from redis.asyncio import Redis

from packages.modules.benchmark.dataset import DatasetRepository
from packages.modules.benchmark.domain import CaseResult
from packages.modules.benchmark.metrics import aggregate

TERMINAL = {"completed", "completed_with_errors", "cancelled", "failed", "invalidated"}
_OWNER = "if redis.call('GET', KEYS[1]) ~= ARGV[1] then return -1 end\n"


class RunConflict(RuntimeError):
    def __init__(self, run_id):
        self.run_id = run_id
        super().__init__(f"Benchmark run {run_id} is already active")


class LeaseLost(RuntimeError):
    pass


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def case_key(case_id):
    return sha256(case_id.encode()).hexdigest()


class BenchmarkStore:
    def __init__(self, root: Path, *, redis, namespace="ai4life:benchmarks"):
        self.root = Path(root)
        self.redis = redis
        self.namespace = namespace

    @classmethod
    def from_settings(cls, settings):
        return cls(settings.root, redis=Redis.from_url(settings.redis_url, decode_responses=True),
                   namespace=settings.benchmark_namespace)

    def _run(self, run_id):
        if not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise ValueError("Invalid benchmark run ID")
        return self.root / run_id

    def _key(self, run_id, suffix):
        self._run(run_id)
        return f"{self.namespace}:{run_id}:{suffix}"

    @property
    def active_key(self):
        return self.namespace + ":active"

    @staticmethod
    def _write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(data, ensure_ascii=False, sort_keys=True).encode()
        temporary = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            temporary.write_bytes(encoded)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return sha256(encoded).hexdigest()

    def manifest(self, run_id):
        path = self._run(run_id) / "manifest.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def source(self, run_id):
        text = json.loads((self._run(run_id) / "source.json").read_text(encoding="utf-8"))["text"]
        if sha256(text.encode()).hexdigest() != self.manifest(run_id)["source_hash"]:
            raise ValueError("Benchmark source snapshot checksum mismatch")
        return text

    async def create(self, manifest, *, source_text):
        run_id = manifest["run_id"]
        manifest = {"created_at": utc_now(), "created_ts": time.time(), **manifest}
        self._write(self._run(run_id) / "source.json", {"text": source_text})
        self._write(self._run(run_id) / "manifest.json", manifest)
        existing = await self.redis.eval("""
            local active = redis.call('GET', KEYS[1])
            if active then return active end
            redis.call('SET', KEYS[1], ARGV[1])
            redis.call('HSET', KEYS[2], 'state', 'queued', 'done', 0, 'failed', 0,
                       'cancel_requested', 0, 'created_at', ARGV[2])
            redis.call('ZADD', KEYS[3], ARGV[3], ARGV[1])
            return ''
        """, 3, self.active_key, self._key(run_id, "meta"), self.namespace + ":runs",
            run_id, manifest["created_at"], manifest["created_ts"])
        if existing:
            raise RunConflict(existing)

    async def claim(self, run_id, owner, lease_seconds):
        result = await self.redis.eval("""
            local state = redis.call('HGET', KEYS[2], 'state')
            if not state or (state ~= 'queued' and state ~= 'running' and state ~= 'cancelling') then return 0 end
            if redis.call('EXISTS', KEYS[1]) == 1 then return 0 end
            redis.call('SET', KEYS[1], ARGV[1], 'EX', ARGV[2])
            redis.call('HSET', KEYS[2], 'owner', ARGV[1], 'heartbeat_at', ARGV[3])
            redis.call('HSETNX', KEYS[2], 'started_at', ARGV[3])
            if state ~= 'cancelling' then redis.call('HSET', KEYS[2], 'state', 'running') end
            redis.call('DEL', KEYS[3])
            return 1
        """, 3, self._key(run_id, "lease"), self._key(run_id, "meta"), self._key(run_id, "inflight"),
            owner, lease_seconds, utc_now())
        return result == 1

    async def heartbeat(self, run_id, owner, lease_seconds):
        result = await self.redis.eval(_OWNER + """
            redis.call('EXPIRE', KEYS[1], ARGV[2])
            redis.call('HSET', KEYS[2], 'heartbeat_at', ARGV[3])
            return 1
        """, 2, self._key(run_id, "lease"), self._key(run_id, "meta"),
            owner, lease_seconds, utc_now())
        return result == 1

    async def mark_case_started(self, run_id, owner, case_id):
        result = await self.redis.eval(_OWNER + """
            if redis.call('HGET', KEYS[2], 'cancel_requested') == '1' then return 0 end
            redis.call('SADD', KEYS[3], ARGV[2])
            return 1
        """, 3, self._key(run_id, "lease"), self._key(run_id, "meta"), self._key(run_id, "inflight"),
            owner, case_id)
        if result == -1:
            raise LeaseLost("Benchmark processing lease lost")
        return result == 1

    async def save_case(self, run_id, owner, result):
        result = result.model_dump(mode="json") if hasattr(result, "model_dump") else result
        result = CaseResult.model_validate(result).model_dump(mode="json")
        if result["state"] not in {"completed", "failed", "skipped"}:
            raise ValueError("Only terminal case results may be committed")
        if result["case_id"] not in self.manifest(run_id)["selected_case_ids"]:
            raise ValueError("Case is not selected for this run")
        key = case_key(result["case_id"])
        filename = f"{key}-{uuid4().hex}.json"
        path = self._run(run_id) / "cases" / filename
        digest = self._write(path, result)
        short = {field: result[field] for field in (
            "case_id", "state", "difficulty", "type", "needs_image", "hops", "metrics", "usage", "agentic",
        )}
        short["timings"] = {key: value for key, value in result["timings"].items() if key.endswith("_ms")}
        try:
            committed = await self.redis.eval(_OWNER + """
                if redis.call('HEXISTS', KEYS[3], ARGV[2]) == 1 then return 0 end
                redis.call('HSET', KEYS[3], ARGV[2], ARGV[3])
                redis.call('HSET', KEYS[4], ARGV[2], ARGV[4])
                redis.call('HINCRBY', KEYS[2], 'done', 1)
                if ARGV[5] == 'failed' then redis.call('HINCRBY', KEYS[2], 'failed', 1) end
                redis.call('SREM', KEYS[5], ARGV[6])
                return 1
            """, 5, self._key(run_id, "lease"), self._key(run_id, "meta"), self._key(run_id, "cases"),
                self._key(run_id, "summary"), self._key(run_id, "inflight"), owner, key,
                json.dumps({"file": filename, "sha256": digest}), json.dumps(short, ensure_ascii=False),
                result["state"], result["case_id"])
        except Exception:
            # A transient lost response can mean the commit succeeded. Keep
            # the content-addressed candidate; only the committed ref is read.
            raise
        if committed != 1:
            path.unlink(missing_ok=True)
        if committed == -1:
            raise LeaseLost("Stale worker cannot commit benchmark result")
        return committed == 1

    async def request_cancel(self, run_id):
        await self.redis.eval("""
            local state = redis.call('HGET', KEYS[1], 'state')
            if state == 'queued' then
                redis.call('HSET', KEYS[1], 'state', 'cancelled', 'cancel_requested', 1, 'ended_at', ARGV[2])
                if redis.call('GET', KEYS[2]) == ARGV[1] then redis.call('DEL', KEYS[2]) end
            elseif state == 'running' or state == 'cancelling' then
                redis.call('HSET', KEYS[1], 'state', 'cancelling', 'cancel_requested', 1)
            end
            return 1
        """, 2, self._key(run_id, "meta"), self.active_key, run_id, utc_now())

    async def finish(self, run_id, owner, state, *, error=None):
        if state not in TERMINAL:
            raise ValueError("Invalid terminal benchmark state")
        result = await self.redis.eval(_OWNER + """
            redis.call('HSET', KEYS[2], 'state', ARGV[2], 'ended_at', ARGV[3], 'error', ARGV[5])
            redis.call('DEL', KEYS[1], KEYS[4])
            if redis.call('GET', KEYS[3]) == ARGV[4] then redis.call('DEL', KEYS[3]) end
            return 1
        """, 4, self._key(run_id, "lease"), self._key(run_id, "meta"), self.active_key,
            self._key(run_id, "inflight"), owner, state, utc_now(), run_id,
            json.dumps(error, ensure_ascii=False) if error else "")
        if result != 1:
            raise LeaseLost("Stale worker cannot finalize benchmark")

    async def fail_enqueue(self, run_id, error):
        await self.redis.eval("""
            if redis.call('HGET', KEYS[1], 'state') ~= 'queued' then return 0 end
            redis.call('HSET', KEYS[1], 'state', 'failed', 'ended_at', ARGV[2], 'error', ARGV[3])
            if redis.call('GET', KEYS[2]) == ARGV[1] then redis.call('DEL', KEYS[2]) end
            return 1
        """, 2, self._key(run_id, "meta"), self.active_key, run_id, utc_now(), json.dumps(error))

    async def control(self, run_id):
        metadata = await self.redis.hgetall(self._key(run_id, "meta"))
        if not metadata:
            raise FileNotFoundError("Benchmark run not found")
        return metadata

    async def get(self, run_id, *, include_summary=True):
        metadata = await self.control(run_id)
        manifest = self.manifest(run_id)
        lease = bool(await self.redis.exists(self._key(run_id, "lease")))
        result = {
            **manifest, **{key: value for key, value in metadata.items() if key not in {"owner", "done", "failed", "error"}},
            "progress": {"done": int(metadata.get("done", 0)), "total": len(manifest["selected_case_ids"]),
                         "failed": int(metadata.get("failed", 0)),
                         "active_case_ids": sorted(await self.redis.smembers(self._key(run_id, "inflight")))},
            "error": json.loads(metadata["error"]) if metadata.get("error") else None,
            "has_lease": lease,
            "recoverable": metadata["state"] not in TERMINAL and not lease
            and (metadata["state"] != "queued" or time.time() - manifest["created_ts"] >= 30),
        }
        if include_summary:
            short = [json.loads(value) for value in await self.redis.hvals(self._key(run_id, "summary"))]
            result["summary"] = aggregate(short)
        return result

    async def list_runs(self, limit=50):
        ids = await self.redis.zrevrange(self.namespace + ":runs", 0, limit - 1)
        return [await self.get(run_id, include_summary=False) for run_id in ids]

    async def completed_case_ids(self, run_id):
        refs = await self.redis.hkeys(self._key(run_id, "cases"))
        return {case_id for case_id in self.manifest(run_id)["selected_case_ids"] if case_key(case_id) in refs}

    def _dataset(self, run_id):
        manifest = self.manifest(run_id)
        repo = DatasetRepository(data_root=self.root, artifacts_root=self.root)
        dataset = repo.read(manifest["dataset_id"])
        if dataset.sha256 != manifest["dataset_hash"]:
            raise ValueError("Benchmark dataset snapshot changed")
        return dataset

    def _read_case(self, run_id, case, reference):
        if not reference:
            return {"case_id": case.id, "case_key": case_key(case.id), "question": case.question,
                    "difficulty": case.difficulty, "type": case.type, "needs_image": case.needs_image,
                    "hops": case.hops, "state": "pending", "metrics": {}, "timings": {}}
        ref = json.loads(reference)
        if not re.fullmatch(r"[0-9a-f]{64}-[0-9a-f]{32}\.json", ref["file"]):
            raise ValueError("Invalid case artifact reference")
        content = (self._run(run_id) / "cases" / ref["file"]).read_bytes()
        if sha256(content).hexdigest() != ref["sha256"]:
            raise ValueError("Benchmark case checksum mismatch")
        result = json.loads(content)
        result["case_key"] = case_key(case.id)
        return result

    async def cases(self, run_id, *, offset=0, limit=50):
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError("Invalid benchmark pagination")
        await self.control(run_id)
        ids = self.manifest(run_id)["selected_case_ids"]
        dataset = {case.id: case for case in self._dataset(run_id).cases}
        refs = await self.redis.hgetall(self._key(run_id, "cases"))
        result = []
        for case_id in ids[offset:offset + limit]:
            row = self._read_case(run_id, dataset[case_id], refs.get(case_key(case_id)))
            result.append({key: value for key, value in row.items() if key not in {
                "passages", "supplied_context", "gold", "grading", "citations",
            }})
        return {"cases": result, "next_offset": offset + limit if offset + limit < len(ids) else None,
                "total": len(ids)}

    async def case(self, run_id, case_id):
        await self.control(run_id)
        ids = self.manifest(run_id)["selected_case_ids"]
        if case_id not in ids:
            case_id = next((item for item in ids if case_key(item) == case_id), None)
        if case_id is None:
            raise KeyError("Case not selected for this benchmark")
        dataset = {case.id: case for case in self._dataset(run_id).cases}
        reference = await self.redis.hget(self._key(run_id, "cases"), case_key(case_id))
        result = self._read_case(run_id, dataset[case_id], reference)
        result["gold"] = dataset[case_id].model_dump(include={"answer", "key_facts", "evidence", "pages", "section"})
        return result

    async def export_snapshot(self, run_id):
        """Freeze references and summary atomically; stream immutable files later."""
        await self.control(run_id)
        pipeline = self.redis.pipeline(transaction=True)
        pipeline.hgetall(self._key(run_id, "meta"))
        pipeline.hgetall(self._key(run_id, "cases"))
        pipeline.hvals(self._key(run_id, "summary"))
        metadata, references, summaries = await pipeline.execute()
        manifest = self.manifest(run_id)
        dataset = {case.id: case for case in self._dataset(run_id).cases}

        def cases():
            for case_id in manifest["selected_case_ids"]:
                result = self._read_case(run_id, dataset[case_id], references.get(case_key(case_id)))
                result["gold"] = dataset[case_id].model_dump(include={"answer", "key_facts", "evidence", "pages", "section"})
                yield result

        header = {"manifest": manifest, "state": metadata["state"],
                  "summary": aggregate([json.loads(value) for value in summaries])}
        return header, cases

    async def close(self):
        await self.redis.aclose()
