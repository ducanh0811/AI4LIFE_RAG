"""Run with pytest, or stdlib unittest inside the existing Docker network.

Live Redis tests require BENCHMARK_TEST_REDIS_URL and use a unique namespace;
no FLUSHDB/FLUSHALL and no application keys are touched.
"""

import json
import os
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from redis.asyncio import Redis

from packages.modules.benchmark.dataset import DatasetRepository
from packages.modules.benchmark.store import BenchmarkStore, LeaseLost, RunConflict


class StorePathTests(unittest.TestCase):
    def test_run_paths_are_opaque_and_cannot_escape_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            store = BenchmarkStore(Path(directory), redis=None, namespace="test")
            with self.assertRaisesRegex(ValueError, "run ID"):
                store.manifest("../../outside")


@unittest.skipUnless(os.getenv("BENCHMARK_TEST_REDIS_URL"), "Live Redis URL not configured")
class RedisStoreTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.redis = Redis.from_url(os.environ["BENCHMARK_TEST_REDIS_URL"], decode_responses=True)
        await self.redis.ping()
        self.namespace = "benchmark-test:" + uuid4().hex
        self.store = BenchmarkStore(self.root, redis=self.redis, namespace=self.namespace)
        fixture = Path(__file__).parent / "fixtures/small.json"
        self.dataset = DatasetRepository(data_root=self.root, artifacts_root=self.root).import_cases(
            "small.json", json.loads(fixture.read_text(encoding="utf-8")),
        )

    async def asyncTearDown(self):
        keys = [key async for key in self.redis.scan_iter(match=self.namespace + ":*")]
        if keys:
            await self.redis.unlink(*keys)
        await self.store.close()
        self.directory.cleanup()

    async def create(self):
        text = "<!-- page 1 -->\nMạng truyền dữ liệu."
        manifest = {
            "run_id": uuid4().hex, "dataset_id": self.dataset.id, "dataset_hash": self.dataset.sha256,
            "source_hash": sha256(text.encode()).hexdigest(), "selected_case_ids": ["Q1", "Q2", "Q3"],
            "config": {"dataset_id": self.dataset.id, "mode": "retrieval"},
        }
        await self.store.create(manifest, source_text=text)
        return manifest["run_id"]

    def result(self, case_id="Q1"):
        return {"case_id": case_id, "state": "completed", "question": "Câu hỏi?",
                "difficulty": "easy", "type": "fact", "needs_image": False, "hops": 1,
                "metrics": {"retrieval": {"evidence_recall_at_k": 1.0}}, "timings": {"total_ms": 10}}

    async def test_single_active_run_and_idempotent_case_commit(self):
        run = await self.create()
        with self.assertRaises(RunConflict):
            await self.create()
        self.assertTrue(await self.store.claim(run, "owner", 600))
        self.assertTrue(await self.store.save_case(run, "owner", self.result()))
        self.assertFalse(await self.store.save_case(run, "owner", self.result()))
        status = await self.store.get(run)
        self.assertEqual(status["progress"]["done"], 1)
        self.assertEqual(status["progress"]["total"], 3)
        self.assertEqual((await self.store.case(run, "Q1"))["case_id"], "Q1")
        await self.store.finish(run, "owner", "cancelled")
        self.assertEqual((await self.store.get(run))["state"], "cancelled")

    async def test_cancel_queued_is_terminal_but_running_waits_for_current_case(self):
        queued = await self.create()
        await self.store.request_cancel(queued)
        self.assertEqual((await self.store.get(queued))["state"], "cancelled")
        running = await self.create()
        self.assertTrue(await self.store.claim(running, "owner", 600))
        await self.store.request_cancel(running)
        self.assertEqual((await self.store.get(running))["state"], "cancelling")
        self.assertTrue(await self.store.save_case(running, "owner", self.result()))
        self.assertFalse(await self.store.heartbeat(running, "wrong-owner", 600))
        with self.assertRaises(LeaseLost):
            await self.store.finish(running, "wrong-owner", "completed")
        await self.store.finish(running, "owner", "cancelled")

    async def test_detail_and_history_are_persisted_and_full_context_not_in_status(self):
        run = await self.create()
        await self.store.claim(run, "owner", 600)
        result = {**self.result(), "passages": [{"text": "PRIVATE SOURCE"}],
                  "supplied_context": [{"text": "PRIVATE CONTEXT"}]}
        await self.store.save_case(run, "owner", result)
        status = await self.store.get(run)
        self.assertNotIn("PRIVATE", json.dumps(status))
        listing = await self.store.cases(run, offset=0, limit=2)
        self.assertEqual(listing["next_offset"], 2)
        self.assertNotIn("passages", listing["cases"][0])
        self.assertEqual((await self.store.case(run, "Q1"))["passages"], result["passages"])
        reopened = BenchmarkStore(self.root, redis=self.redis, namespace=self.namespace)
        self.assertEqual((await reopened.get(run))["progress"]["done"], 1)
        self.assertEqual((await self.store.list_runs())[0]["run_id"], run)

    async def test_lost_owner_cannot_commit_after_another_worker_claims(self):
        import asyncio

        run = await self.create()
        self.assertTrue(await self.store.claim(run, "first", 1))
        await asyncio.sleep(1.1)
        self.assertTrue(await self.store.claim(run, "second", 600))
        with self.assertRaises(LeaseLost):
            await self.store.save_case(run, "first", self.result())
        self.assertTrue(await self.store.save_case(run, "second", self.result()))
        self.assertEqual((await self.store.get(run))["progress"]["done"], 1)


if __name__ == "__main__":
    unittest.main()
