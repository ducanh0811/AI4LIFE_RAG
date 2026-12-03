from importlib import import_module

from packages.modules.ingestion.core.celery_app import celery_app


def test_every_configured_worker_module_can_be_imported():
    for module in celery_app.conf.include:
        import_module(module)
    assert "ingestion.process_normalized_document" in celery_app.tasks
