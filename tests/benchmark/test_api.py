import json
import os
import unittest
from hashlib import sha256
from types import SimpleNamespace

import httpx
from fastapi import FastAPI

from packages.modules.benchmark.api import router
from packages.modules.benchmark.config import BenchmarkSettings
from packages.modules.benchmark.service import BenchmarkService
from packages.modules.ingestion.integrations.artifacts import IngestionArtifacts
from tests.benchmark import test_store as store_tests


class Queue:
    def __init__(self):
        self.ids = []

    def enqueue(self, run_id):
        self.ids.append(run_id)


@unittest.skipUnless(os.getenv("BENCHMARK_TEST_REDIS_URL"), "Live Redis URL not configured")
class BenchmarkApiRedisTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUpStore = store_tests.RedisStoreTests.asyncSetUp
    asyncTearDownStore = store_tests.RedisStoreTests.asyncTearDown

    async def asyncSetUp(self):
        await self.asyncSetUpStore()
        self.artifacts = IngestionArtifacts(self.root / "ingestion")
        source = "<!-- page 1 -->\nMạng truyền dữ liệu."
        self.artifacts.snapshot("book-job", source)
        self.artifacts.complete("book-job", {"source_uri": "local://book.md",
            "source_hash": sha256(source.encode()).hexdigest(), "chunks": []})
        self.queue = Queue()
        self.settings = BenchmarkSettings(_env_file=None, data_dir=self.root / "data",
                                           artifacts_dir=self.root / "ingestion")
        self.settings.data_dir.mkdir()
        self.service = BenchmarkService(
            settings=self.settings, store=self.store, artifacts=self.artifacts, queue=self.queue,
            app_settings=SimpleNamespace(llm_model="answer-model", llm_base_url="https://llm.test/v1",
                llm_api_key="NEVER IN MANIFEST", llm_timeout_seconds=90, llm_max_tokens=4096,
                embedding_model="harrier", qdrant_collection_name="test_chunks", chat_context_chars=24000),
        )
        self.app = FastAPI()
        self.app.state.benchmarks = self.service
        self.app.include_router(router, prefix="/v1")
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.asyncTearDownStore()

    async def start(self, **overrides):
        return await self.client.post("/v1/benchmarks/runs", json={
            "dataset_id": self.dataset.id, **overrides,
        })

    async def test_start_poll_conflict_cancel_and_history(self):
        first = await self.start()
        self.assertEqual(first.status_code, 202, first.text)
        run = first.json()["run_id"]
        self.assertEqual(self.queue.ids, [run])
        conflict = await self.start()
        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(conflict.json()["detail"]["run_id"], run)
        state = (await self.client.get(f"/v1/benchmarks/runs/{run}")).json()
        self.assertEqual(state["progress"]["total"], 3)
        self.assertNotIn("NEVER IN MANIFEST", json.dumps(state))
        self.assertEqual((await self.client.post(f"/v1/benchmarks/runs/{run}/cancel")).json()["state"], "cancelled")
        self.assertEqual((await self.client.get("/v1/benchmarks/runs")).json()["runs"][0]["run_id"], run)

    async def test_upload_validation_size_limit_and_pending_case_detail(self):
        bad = await self.client.post("/v1/benchmarks/datasets", json={"name": "bad.json", "cases": []})
        self.assertEqual(bad.status_code, 422)
        oversized = await self.client.post("/v1/benchmarks/datasets", content=b" " * (10 * 1024 * 1024 + 1))
        self.assertEqual(oversized.status_code, 413)
        response = await self.start(filters={"case_ids": ["Q1"]})
        self.assertEqual(response.status_code, 202)
        run = response.json()["run_id"]
        detail = (await self.client.get(f"/v1/benchmarks/runs/{run}/cases/Q1")).json()
        self.assertEqual(detail["gold"]["answer"], self.dataset.cases[0].answer)
        self.assertEqual((await self.client.get(f"/v1/benchmarks/runs/{run}/cases?limit=0")).status_code, 422)

    async def test_wrong_index_and_missing_run_are_explicit(self):
        self.assertEqual((await self.start(expected_source_uri="local://different.md")).status_code, 409)
        self.assertEqual((await self.client.get("/v1/benchmarks/runs/" + "a" * 32)).status_code, 404)
        self.artifacts.begin("incomplete")
        self.assertEqual((await self.start()).status_code, 409)

    async def test_exports_keep_full_json_and_escape_csv_formulas(self):
        response = await self.start(filters={"case_ids": ["Q1"]})
        run = response.json()["run_id"]
        await self.store.claim(run, "owner", 600)
        result = {"case_id": "Q1", "state": "completed", "question": "=1+1",
            "answer": "@malicious", "difficulty": "easy", "type": "fact", "hops": 1,
            "needs_image": False, "passages": [{"text": "REAL SOURCE"}], "metrics": {}, "timings": {}}
        await self.store.save_case(run, "owner", result)
        await self.store.finish(run, "owner", "completed")
        exported = await self.client.get(f"/v1/benchmarks/runs/{run}/export?format=json")
        self.assertEqual(exported.status_code, 200)
        self.assertEqual(exported.json()["cases"][0]["passages"], result["passages"])
        csv = await self.client.get(f"/v1/benchmarks/runs/{run}/export?format=csv")
        self.assertIn("'=1+1", csv.text)
        self.assertIn("'@malicious", csv.text)
        self.assertIn("attachment", csv.headers["content-disposition"])


if __name__ == "__main__":
    unittest.main()
