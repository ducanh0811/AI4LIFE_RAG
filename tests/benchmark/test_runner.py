import asyncio
import os
import unittest
from hashlib import sha256
from uuid import uuid4

from packages.modules.benchmark.config import BenchmarkSettings
from packages.modules.benchmark.runner import BenchmarkRunner
from packages.modules.ingestion.integrations.artifacts import IngestionArtifacts
from tests.benchmark import test_store as store_tests


class CaseRunner:
    def __init__(self, *, fail=None, hook=None):
        self.calls = []
        self.fail = fail or set()
        self.hook = hook

    async def run(self, case, config):
        self.calls.append(case.id)
        if self.hook:
            await self.hook(case)
        if case.id in self.fail:
            raise RuntimeError("case provider failed")
        from packages.modules.benchmark.domain import CaseResult

        return CaseResult(case_id=case.id, state="completed", question=case.question,
                          difficulty=case.difficulty, type=case.type,
                          needs_image=case.needs_image, hops=case.hops)


@unittest.skipUnless(os.getenv("BENCHMARK_TEST_REDIS_URL"), "Live Redis URL not configured")
class RunnerRedisTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = store_tests.RedisStoreTests.asyncSetUp
    asyncTearDown = store_tests.RedisStoreTests.asyncTearDown

    async def create(self):
        text = "<!-- page 1 -->\nMạng truyền dữ liệu."
        self.artifacts = IngestionArtifacts(self.root / "ingestion")
        self.artifacts.snapshot("book-job", text)
        self.artifacts.complete("book-job", {"source_uri": "local://book.md",
            "source_hash": sha256(text.encode()).hexdigest(), "chunks": []})
        manifest = {"run_id": uuid4().hex, "dataset_id": self.dataset.id,
            "dataset_hash": self.dataset.sha256, "source_hash": sha256(text.encode()).hexdigest(),
            "ingestion_job_id": "book-job", "source_uri": "local://book.md",
            "selected_case_ids": ["Q1", "Q2", "Q3"],
            "config": {"dataset_id": self.dataset.id, "mode": "retrieval"}}
        await self.store.create(manifest, source_text=text)
        return manifest["run_id"]

    def runner(self, cases, *, timeout=300):
        return BenchmarkRunner(store=self.store, artifacts=self.artifacts, case_runner=cases,
            settings=BenchmarkSettings(_env_file=None, benchmark_case_timeout_seconds=timeout))

    async def test_case_error_is_checkpointed_and_other_cases_continue(self):
        run = await self.create()
        cases = CaseRunner(fail={"Q1"})
        await self.runner(cases).run(run)
        state = await self.store.get(run)
        self.assertEqual(state["state"], "completed_with_errors")
        self.assertEqual(state["progress"]["done"], 3)
        self.assertEqual(state["progress"]["failed"], 1)
        self.assertEqual(cases.calls, ["Q1", "Q2", "Q3"])

    async def test_cancel_does_not_start_a_new_case(self):
        run = await self.create()

        async def cancel(case):
            await self.store.request_cancel(run)

        cases = CaseRunner(hook=cancel)
        await self.runner(cases).run(run)
        self.assertEqual(cases.calls, ["Q1"])
        state = await self.store.get(run)
        self.assertEqual(state["state"], "cancelled")
        self.assertEqual(state["progress"]["done"], 1)

    async def test_worker_configuration_change_invalidates_before_case_calls(self):
        run = await self.create()
        cases = CaseRunner()
        runner = self.runner(cases)
        runner.runtime_signature = {"code_fingerprint": "different-worker-build"}
        self.assertEqual(await runner.run(run), "invalidated")
        self.assertEqual(cases.calls, [])
        self.assertEqual((await self.store.get(run))["error"]["stage"], "source_guard")

    async def test_reindex_during_case_invalidates_run_instead_of_mixing_sources(self):
        run = await self.create()

        async def change_source(case):
            self.artifacts.begin("another-job")

        cases = CaseRunner(hook=change_source)
        await self.runner(cases).run(run)
        state = await self.store.get(run)
        self.assertEqual(state["state"], "invalidated")
        self.assertEqual(state["progress"]["done"], 0)
        self.assertEqual(cases.calls, ["Q1"])

    async def test_redelivery_resumes_only_uncommitted_cases(self):
        run = await self.create()
        await self.store.claim(run, "crashed-worker", 1)
        first = await CaseRunner().run(self.dataset.cases[0], None)
        await self.store.save_case(run, "crashed-worker", first)
        await asyncio.sleep(1.1)
        cases = CaseRunner()
        await self.runner(cases).run(run)
        self.assertEqual(cases.calls, ["Q2", "Q3"])
        self.assertEqual((await self.store.get(run))["state"], "completed")
        await self.runner(cases).run(run)
        self.assertEqual(cases.calls, ["Q2", "Q3"])

    async def test_timeout_is_per_case_and_a_live_lease_is_not_stolen(self):
        run = await self.create()
        await self.store.claim(run, "live-worker", 600)
        cases = CaseRunner()
        self.assertEqual(await self.runner(cases).run(run), "leased")
        self.assertEqual(cases.calls, [])
        await self.store.finish(run, "live-worker", "cancelled")
        run = await self.create()

        async def slow(case):
            if case.id == "Q1":
                await asyncio.sleep(0.1)

        await self.runner(CaseRunner(hook=slow), timeout=0.02).run(run)
        self.assertEqual((await self.store.get(run))["state"], "completed_with_errors")
        self.assertEqual((await self.store.get(run))["progress"]["done"], 3)


if __name__ == "__main__":
    unittest.main()
