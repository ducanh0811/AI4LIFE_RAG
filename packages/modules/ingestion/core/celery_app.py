"""Celery application shared by the API process and Celery worker."""

from __future__ import annotations

from celery import Celery
from celery.signals import worker_process_init

from packages.logging import configure_logging
from packages.modules.ingestion.core.config import get_settings

settings = get_settings()
celery_app = Celery(
    "ingestion-service",
    broker=settings.celery_broker_url,
    include=["packages.modules.ingestion.services.celery_tasks", "packages.modules.benchmark.tasks"],
)
celery_app.conf.update(
    accept_content=["json"],
    task_serializer="json",
    result_serializer="json",
    task_ignore_result=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    worker_concurrency=4,
    broker_transport_options={
        "visibility_timeout": settings.celery_redis_visibility_timeout_seconds,
    },
)


@worker_process_init.connect
def _init_logging(**_: object) -> None:
    configure_logging(settings)


# Import after configuring the app so API processes and Celery workers register
# the same task name deterministically.
import packages.modules.benchmark.tasks  # noqa: E402, F401
import packages.modules.ingestion.services.celery_tasks  # noqa: E402, F401
