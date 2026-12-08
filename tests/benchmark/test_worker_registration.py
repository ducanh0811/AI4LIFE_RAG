from unittest.mock import patch

from packages.config import Settings
from packages.main import create_app


def test_public_application_registers_benchmark_routes():
    app = create_app(Settings(_env_file=None))
    assert "/v1/benchmarks/runs" in app.openapi()["paths"]
    assert app.state.benchmarks.settings.data_dir == app.state.container.settings.data_dir


def test_worker_registers_run_id_only_task():
    from packages.modules.benchmark.tasks import BenchmarkTaskQueue
    from packages.modules.ingestion.core.celery_app import celery_app

    assert "benchmark.run" in celery_app.tasks
    with patch.object(celery_app, "send_task") as send:
        BenchmarkTaskQueue().enqueue("a" * 32)
    send.assert_called_once_with("benchmark.run", kwargs={"run_id": "a" * 32},
                                 task_id="a" * 32, retry=False)


def test_leased_delivery_retries_instead_of_acknowledging():
    from packages.modules.benchmark.tasks import run_benchmark

    with patch("packages.modules.benchmark.tasks._execute", return_value="leased"), patch.object(
        run_benchmark, "retry", side_effect=RuntimeError("retry scheduled"),
    ) as retry:
        import pytest

        with pytest.raises(RuntimeError, match="retry scheduled"):
            run_benchmark.run("a" * 32)
    assert retry.call_args.kwargs["countdown"] > 0
