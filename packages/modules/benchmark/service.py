"""Read-only index preflight, frozen run creation, queueing and history access."""

import os
import subprocess
from hashlib import sha256
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from packages.modules.agentic_rag.prompts import AGENTIC_PROMPT_VERSION
from packages.modules.benchmark.dataset import DatasetRepository, development_split, select_cases
from packages.modules.benchmark.grading import GRADER_PROMPT_VERSION
from packages.modules.benchmark.metrics import METRIC_VERSION
from packages.modules.benchmark.store import TERMINAL
from packages.modules.ingestion.services.chunking.book_source import BOOK_NAME


class IndexUnavailable(RuntimeError):
    pass


def code_fingerprint():
    root = Path(__file__).resolve().parents[2]
    digest = sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def code_revision():
    if os.getenv("APP_REVISION"):
        return os.environ["APP_REVISION"]
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=2)
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


class BenchmarkService:
    def __init__(self, *, settings, app_settings, store, artifacts, queue):
        self.settings, self.app_settings = settings, app_settings
        self.store, self.artifacts, self.queue = store, artifacts, queue
        self.datasets = DatasetRepository(data_root=settings.data_dir, artifacts_root=store.root)

    def config(self):
        current = self.artifacts.current()
        if current:
            record = self.artifacts.result(current["ingestion_job_id"]) or {}
            current = {**current, "source_uri": record.get("source_uri"),
                       "source_hash": record.get("source_hash"), "chunk_count": record.get("chunk_count"),
                       "processing_profile": record.get("processing_profile", "default"),
                       "enrichment_enabled": record.get("enrichment_enabled", False)}
        return {"current_index": current, "answer_model": self.app_settings.llm_model,
                "judge_model": self.settings.mistral_judge_model,
                "embedding_model": self.app_settings.embedding_model,
                "defaults": {"mode": "retrieval", "top_k": 8, "top_n": 50,
                             "concurrency": self.settings.benchmark_concurrency, "judge_enabled": True},
                "metric_version": METRIC_VERSION}

    def _preflight(self, config, dataset):
        try:
            job = self.artifacts.require_ready()
            if not job:
                raise ValueError("No indexed source is ready; run ingestion first")
            record = self.artifacts.result(job) or {}
            text = self.artifacts.snapshot(job)
            if text is None or not record.get("source_uri"):
                raise ValueError("Indexed source snapshot/metadata is missing")
            if config.expected_source_uri and config.expected_source_uri != record["source_uri"]:
                raise ValueError("Current indexed source differs from the selected source")
            if Path(dataset.name).name == "Benchmark-Mang-truyen-thong-cong-nghiep.json":
                parsed = urlsplit(record.get("original_source_uri") or record["source_uri"])
                if unquote(parsed.netloc + parsed.path).strip("/") != BOOK_NAME:
                    raise ValueError("This benchmark requires the indexed industrial-network book")
            digest = sha256(text.encode()).hexdigest()
            if record.get("source_hash") and record["source_hash"] != digest:
                raise ValueError("Indexed source checksum does not match snapshot")
            return job, record, text, digest
        except (ValueError, RuntimeError, FileNotFoundError) as error:
            raise IndexUnavailable(str(error)) from error

    async def start(self, config):
        dataset = self.datasets.read(config.dataset_id)
        selected = select_cases(dataset.cases, config.filters)
        if not selected:
            raise ValueError("No cases match the selected filters")
        job, record, source, source_hash = self._preflight(config, dataset)
        if config.mode == "qa" and not self.app_settings.llm_model.strip():
            raise ValueError("An answer model must be configured for QA")
        judge_model = self.settings.mistral_judge_model
        if config.judge_enabled and not self.settings.mistral_judge_api_key:
            raise ValueError("DEEPSEEK_API_KEY (Mistral API key) must be configured for LLM judge")
        if config.parent_run_id:
            parent = await self.store.get(config.parent_run_id, include_summary=False)
            if parent["dataset_hash"] != dataset.sha256 or parent["source_hash"] != source_hash:
                raise ValueError("Parent run has a different dataset or source snapshot")
        development, holdout = development_split(dataset.cases)
        semantic = record.get("preparation") or {}
        run_id = uuid4().hex
        manifest = {
            "run_id": run_id, "dataset_id": dataset.id, "dataset_name": dataset.name,
            "dataset_hash": dataset.sha256, "source_uri": record["source_uri"],
            "source_hash": source_hash, "ingestion_job_id": job,
            "processing_profile": record.get("processing_profile", "default"),
            "enrichment_enabled": record.get("enrichment_enabled", False),
            "enrichment_prompt_version": semantic.get("enrichment_prompt_version"),
            "sectioning_prompt_version": semantic.get("sectioning_prompt_version"),
            "preparation_fingerprint": semantic.get("fingerprint"),
            "collection": self.app_settings.qdrant_collection_name,
            "embedding_model": self.app_settings.embedding_model,
            "answer_model": self.app_settings.llm_model,
            "judge_model": judge_model if config.judge_enabled else None,
            "chat_context_chars": self.app_settings.chat_context_chars,
            "chat_prompt_version": AGENTIC_PROMPT_VERSION,
            "judge_prompt_version": GRADER_PROMPT_VERSION if config.judge_enabled else None,
            "metric_version": METRIC_VERSION, "code_revision": code_revision(),
            "code_fingerprint": code_fingerprint(), "config": config.model_dump(mode="json"),
            "selected_case_ids": [case.id for case in selected],
            "split": {"seed": 20261207, "development": development, "holdout": holdout,
                      "partition": config.filters.partition},
            "parent_run_id": config.parent_run_id, "usage_scope": "generation_and_judge_llm_tokens",
        }
        await self.store.create(manifest, source_text=source)
        try:
            self.queue.enqueue(run_id)
        except Exception as error:
            await self.store.fail_enqueue(run_id, {"stage": "enqueue", "type": type(error).__name__})
            raise RuntimeError("Benchmark could not be queued; the failed run is saved in history") from error
        return await self.store.get(run_id)

    async def resume(self, run_id):
        state = await self.store.get(run_id)
        if state["state"] in TERMINAL or not state["recoverable"]:
            raise IndexUnavailable("Run is terminal or still has a live worker lease")
        self.queue.enqueue(run_id)
        return state
