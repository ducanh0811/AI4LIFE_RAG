"""Celery entry point; only immutable run IDs cross the queue boundary."""

import asyncio

from redis.exceptions import RedisError

from packages.modules.ingestion.core.celery_app import celery_app


class BenchmarkTaskQueue:
    def enqueue(self, run_id):
        celery_app.send_task("benchmark.run", kwargs={"run_id": run_id}, task_id=run_id, retry=False)


async def _execute_async(run_id):
    from packages.main import create_app
    from packages.modules.agentic_rag.prompts import AGENTIC_PROMPT_VERSION
    from packages.modules.benchmark.case_runner import BenchmarkCaseRunner
    from packages.modules.benchmark.grading import (
        GRADER_PROMPT_VERSION,
        MistralJudgeClient,
        SemanticGrader,
    )
    from packages.modules.benchmark.metrics import METRIC_VERSION
    from packages.modules.benchmark.runner import BenchmarkRunner
    from packages.modules.benchmark.service import code_fingerprint

    app = create_app()
    async with app.router.lifespan_context(app):
        service = app.state.benchmarks
        manifest = service.store.manifest(run_id)
        judge_enabled = manifest["config"]["judge_enabled"]
        judge_model = service.settings.mistral_judge_model
        client = (
            MistralJudgeClient(
                api_key=service.settings.mistral_judge_api_key,
                model=judge_model,
                timeout_seconds=service.app_settings.llm_timeout_seconds,
            )
            if judge_enabled
            else None
        )
        try:
            cases = BenchmarkCaseRunner(
                retriever=app.state.retriever, chat=app.state.chat,
                source_text=service.store.source(run_id),
                grader=SemanticGrader(client=client) if client else None,
            )
            signature = {
                "code_fingerprint": code_fingerprint(), "metric_version": METRIC_VERSION,
                "collection": service.app_settings.qdrant_collection_name,
                "embedding_model": service.app_settings.embedding_model,
                "answer_model": service.app_settings.llm_model,
                "judge_model": judge_model if client else None,
                "chat_context_chars": service.app_settings.chat_context_chars,
                "chat_prompt_version": AGENTIC_PROMPT_VERSION,
                "judge_prompt_version": GRADER_PROMPT_VERSION if client else None,
            }
            return await BenchmarkRunner(
                store=service.store, artifacts=service.artifacts, case_runner=cases,
                settings=service.settings, runtime_signature=signature,
            ).run(run_id)
        finally:
            if client:
                await client.close()


def _execute(run_id):
    return asyncio.run(_execute_async(run_id))


@celery_app.task(name="benchmark.run", bind=True, max_retries=None)
def run_benchmark(self, run_id):
    try:
        state = _execute(run_id)
    except RedisError as error:
        raise self.retry(exc=error, countdown=30)
    if state == "leased":
        from packages.modules.benchmark.config import BenchmarkSettings

        raise self.retry(countdown=BenchmarkSettings().benchmark_lease_seconds + 1)
    return state
