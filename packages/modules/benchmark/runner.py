"""Bounded case workers, source-generation guards, cancellation and recovery."""

import asyncio
from hashlib import sha256
from time import perf_counter
from uuid import uuid4

from packages.modules.benchmark.dataset import DatasetRepository
from packages.modules.benchmark.domain import BenchmarkRunConfig, CaseResult
from packages.modules.benchmark.store import TERMINAL, LeaseLost


class CorpusChanged(RuntimeError):
    pass


class BenchmarkRunner:
    def __init__(self, *, store, artifacts, case_runner, settings, runtime_signature=None):
        self.store = store
        self.artifacts = artifacts
        self.case_runner = case_runner
        self.settings = settings
        self.runtime_signature = runtime_signature

    def _guard(self, manifest):
        try:
            job = self.artifacts.require_ready(expected_job=manifest["ingestion_job_id"])
            result = self.artifacts.result(job) or {}
            snapshot = self.artifacts.snapshot(job)
            if snapshot is None or sha256(snapshot.encode()).hexdigest() != manifest["source_hash"]:
                raise ValueError("Source snapshot changed")
            if result.get("source_uri") != manifest["source_uri"]:
                raise ValueError("Indexed source URI changed")
            retriever = getattr(self.case_runner, "retriever", None)
            if "collection" in manifest and getattr(retriever, "collection_name", manifest["collection"]) != manifest["collection"]:
                raise ValueError("Retrieval collection changed")
        except Exception as error:
            raise CorpusChanged(str(error)) from error

    async def run(self, run_id):
        owner = uuid4().hex
        if not await self.store.claim(run_id, owner, self.settings.benchmark_lease_seconds):
            control = await self.store.control(run_id)
            return "terminal" if control["state"] in TERMINAL else "leased"
        stopped, lost = asyncio.Event(), asyncio.Event()
        fatal = []
        workers = []

        async def heartbeat():
            while True:
                await asyncio.sleep(self.settings.benchmark_heartbeat_seconds)
                try:
                    ok = await self.store.heartbeat(run_id, owner, self.settings.benchmark_lease_seconds)
                except Exception:
                    ok = False
                if not ok:
                    lost.set()
                    stopped.set()
                    return

        heart = asyncio.create_task(heartbeat())
        try:
            manifest = self.store.manifest(run_id)
            if self.runtime_signature is not None:
                changed = [key for key, value in self.runtime_signature.items() if manifest.get(key) != value]
                if changed:
                    raise CorpusChanged("Worker configuration changed: " + ", ".join(changed))
            self.store.source(run_id)  # validate frozen source checksum
            self._guard(manifest)
            if hasattr(self.case_runner, "source_text") and sha256(
                self.case_runner.source_text.encode()
            ).hexdigest() != manifest["source_hash"]:
                raise CorpusChanged("Case runner source differs from frozen snapshot")
            dataset = DatasetRepository(data_root=self.store.root, artifacts_root=self.store.root).read(manifest["dataset_id"])
            if dataset.sha256 != manifest["dataset_hash"]:
                raise ValueError("Dataset checksum differs from manifest")
            config = BenchmarkRunConfig.model_validate(manifest["config"])
            by_id = {case.id: case for case in dataset.cases}
            completed = await self.store.completed_case_ids(run_id)
            queue = asyncio.Queue()
            for case_id in manifest["selected_case_ids"]:
                if case_id not in by_id:
                    raise ValueError("Manifest contains a case outside the dataset snapshot")
                if case_id not in completed:
                    queue.put_nowait(by_id[case_id])

            async def worker():
                while not stopped.is_set():
                    control = await self.store.control(run_id)
                    if control.get("cancel_requested") == "1":
                        return
                    try:
                        case = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    try:
                        self._guard(manifest)
                        if not await self.store.mark_case_started(run_id, owner, case.id):
                            return
                        started = perf_counter()
                        try:
                            result = await asyncio.wait_for(self.case_runner.run(case, config),
                                timeout=self.settings.benchmark_case_timeout_seconds)
                        except Exception as error:
                            result = CaseResult(
                                case_id=case.id, state="failed", question=case.question,
                                difficulty=case.difficulty, type=case.type, needs_image=case.needs_image,
                                hops=case.hops, gold=case.model_dump(include={
                                    "answer", "key_facts", "evidence", "pages", "section",
                                }), error={"stage": "timeout" if isinstance(error, TimeoutError) else "case",
                                           "type": type(error).__name__, "detail": str(error)[:800] or type(error).__name__},
                                timings={"total_ms": round((perf_counter() - started) * 1000, 3)},
                            )
                        self._guard(manifest)
                        if lost.is_set():
                            return
                        await self.store.save_case(run_id, owner, result)
                    except CorpusChanged as error:
                        fatal.append(error)
                        stopped.set()
                        return
                    except LeaseLost:
                        lost.set()
                        stopped.set()
                        return
                    finally:
                        queue.task_done()

            workers = [asyncio.create_task(worker()) for _ in range(min(config.concurrency, queue.qsize()))]
            await asyncio.gather(*workers)
            if lost.is_set():
                return "leased"
            if fatal:
                raise fatal[0]
            self._guard(manifest)
            control = await self.store.control(run_id)
            if control.get("cancel_requested") == "1":
                state = "cancelled"
            elif int(control.get("done", 0)) != len(manifest["selected_case_ids"]):
                state = "failed"
            else:
                state = "completed_with_errors" if int(control.get("failed", 0)) else "completed"
            await self.store.finish(run_id, owner, state)
            return state
        except CorpusChanged as error:
            await self.store.finish(run_id, owner, "invalidated", error={
                "stage": "source_guard", "type": type(error).__name__, "detail": str(error)[:800],
            })
            return "invalidated"
        except LeaseLost:
            return "leased"
        except Exception as error:
            await self.store.finish(run_id, owner, "failed", error={
                "stage": "run", "type": type(error).__name__, "detail": str(error)[:800],
            })
            return "failed"
        finally:
            stopped.set()
            for task in workers:
                if not task.done():
                    task.cancel()
            heart.cancel()
            await asyncio.gather(heart, *workers, return_exceptions=True)
